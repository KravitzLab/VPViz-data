"""Extract anatomically identified human VeP nuclei from the Allen HMBA atlas.
This stages an artifact only; it never modifies the existing Pages site.
"""
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
import h5py
import s3fs
from anndata.io import read_elem
from abc_atlas_access.abc_atlas_cache.abc_project_cache import AbcProjectCache

RELEASE = 'releases/20261130/manifest.json'
DIR = 'HMBA-10xMultiome-BG-Cross-Species'
TAX = 'HMBA-BG-taxonomy'
BUCKET = 'allen-brain-cell-atlas'
ROOT = Path('staging/human')
cache = AbcProjectCache.from_cache_dir(cache_dir=Path('abc-cache'))
cache.load_manifest(RELEASE)
print('Release:', cache.current_manifest, flush=True)
assert cache.current_manifest == RELEASE

def metadata(directory, name, index=None):
    df = cache.get_metadata_dataframe(directory=directory, file_name=name)
    return df.set_index(index, verify_integrity=True) if index else df

donor = metadata(DIR, 'donor', 'donor_label')
library = metadata(DIR, 'library', 'library_label')
cell = metadata(DIR, 'cell_metadata', 'cell_label')
humans = donor.index[donor['species_scientific_name'].eq('Homo sapiens')]
vp_libs = library.index[library.region_of_interest_label.eq('VeP')]
selected = cell.loc[cell.donor_label.isin(humans) & cell.library_label.isin(vp_libs), ['donor_label', 'library_label']].copy()
del cell
assert len(selected) and len(selected) < 65536
print('Anatomically sampled human VeP nuclei:', len(selected), flush=True)
print('Per-donor counts:', selected.donor_label.value_counts().to_dict(), flush=True)
coords = metadata(TAX, 'cell_2d_embedding_coordinates', 'cell_label')
membership = metadata(TAX, 'cell_to_cluster_membership', 'cell_label')
selected = selected.join(coords[['x','y']], validate='one_to_one').join(membership[['cluster_alias','cluster_label']], validate='one_to_one')
del coords, membership
annotated = selected.x.notna() & selected.y.notna() & selected.cluster_alias.notna() & selected.cluster_label.notna()
print('Excluded without source embedding or taxonomy:', int((~annotated).sum()), flush=True)
selected = selected.loc[annotated].copy()
assert len(selected) and np.isfinite(selected[['x','y']].to_numpy()).all()
terms = metadata(TAX, 'cluster_to_cluster_annotation_membership')
details = terms.pivot_table(index='cluster_alias', columns='cluster_annotation_term_set_name', values='cluster_annotation_term_name', aggfunc='first')
selected = selected.join(details[['Class','Subclass','Group']], on='cluster_alias', validate='many_to_one')
selected = selected.join(donor[['donor_sex','donor_age']], on='donor_label', validate='many_to_one')
assert selected[['Class','Subclass','Group','donor_sex']].notna().all().all()

# Read the public raw aligned matrix using S3 range requests instead of downloading
# all ~15 GB. The matrix path must match the exact raw expression entry in the
# release manifest; no normalized or similarly named matrix is accepted.
fs = s3fs.S3FileSystem(anon=True)
with fs.open(BUCKET+'/'+RELEASE,'rb') as handle:
    release = json.load(handle)
def strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for key, val in obj.items():
            yield from strings(key)
            yield from strings(val)
    elif isinstance(obj, list):
        for val in obj:
            yield from strings(val)
from urllib.parse import urlparse, unquote
paths = set()
for value in strings(release):
    if not value.lower().endswith('.h5ad') or 'raw' not in value.lower() or 'hmba' not in value.lower() or not any(s in value.lower() for s in ('aligned','cross-species')):
        continue
    if 'expression_matrices/' not in value:
        continue
    path = unquote(value[value.index('expression_matrices/'):])
    paths.add(BUCKET+'/'+path)
assert len(paths)==1, f'Expected one pinned aligned raw matrix, got {paths}'
matrix_path = paths.pop()
print('Pinned raw matrix:', matrix_path, flush=True)
with fs.open(matrix_path,'rb',block_size=8*1024*1024,cache_type='readahead') as handle, h5py.File(handle,'r') as h:
    obs = read_elem(h['obs'])
    var = read_elem(h['var'])
    print('Matrix shape:', h['X'].attrs.get('shape'), 'var columns:', list(var.columns), flush=True)
    assert obs.index.is_unique and var.index.is_unique
    pos = obs.index.get_indexer(selected.index)
    assert (pos>=0).all(), 'Source VP cell missing from raw matrix'
    order = np.argsort(pos)
    pos = pos[order]
    selected = selected.iloc[order]
    gene_table = metadata(DIR,'gene','gene_identifier')
    symbols = gene_table.reindex(var.index)['gene_symbol']
    if symbols.isna().any() and 'gene_symbol' in var:
        symbols = var['gene_symbol']
    assert symbols.notna().all() and symbols.astype(str).str.len().gt(0).all()
    # Retain every raw gene, disambiguating repeated symbols by source identifier.
    ambiguous = symbols.str.upper().duplicated(keep=False)
    genes = [str(s)+' ['+str(i)+']' if a else str(s) for i,s,a in zip(var.index,symbols,ambiguous)]
    assert len(set(g.upper() for g in genes)) == len(genes)
    x = h['X']
    assert x.attrs.get('encoding-type') == 'csr_matrix', 'Expected CSR raw matrix; inspect source encoding before continuing'
    ptr = x['indptr'][:]
    blocks = []
    # Group reads into 512-row spans to avoid thousands of tiny remote requests.
    for block in np.unique(pos//512):
        chosen = pos[pos//512==block]
        lo, hi = int(chosen[0]), int(chosen[-1])+1
        start, stop = int(ptr[lo]), int(ptr[hi])
        local = sp.csr_matrix((x['data'][start:stop],x['indices'][start:stop],ptr[lo:hi+1]-start),shape=(hi-lo,len(genes)))
        blocks.append(local[chosen-lo])
    mat = sp.vstack(blocks,format='csr')
    mat.sum_duplicates()
    mat.eliminate_zeros()
    assert mat.shape==(len(selected),len(genes))
    assert np.isfinite(mat.data).all() and (mat.data>0).all() and (mat.data<=65535).all() and np.equal(mat.data,np.floor(mat.data)).all()
    totals = np.asarray(mat.sum(axis=1,dtype=np.int64)).ravel()
    assert (totals>0).all()
    mat = mat.tocsc()
    mat.sort_indices()
ROOT.mkdir(parents=True,exist_ok=True)
(ROOT/'genes').mkdir(exist_ok=True)
cells=[]
for label,r in selected.iterrows():
    cells.append(dict(id=str(label),x=float(r.x),y=float(r.y),cluster=str(r['Group']),original_cluster=str(r.cluster_alias),cluster_label=str(r.cluster_label),celltype=str(r.Class),neuronal_celltype=str(r.Subclass),sample=str(r.donor_label),sex=str(r.donor_sex).lower(),library=str(r.library_label),age=str(r.donor_age),study='HMBA',region='VeP'))
manifest=dict(species='human',study='HMBA',source_release=RELEASE,source_matrix=matrix_path,license='CC BY-NC 4.0',encoding='u16-gzip',units='log1p(CP10K) of aligned-gene counts',embedding='Published HMBA cross-species embedding, human VeP subset',genes=genes,cells=cells,totals=totals.tolist())
(ROOT/'index.json').write_text(json.dumps(manifest,separators=(',',':'),allow_nan=False))
for j in range(len(genes)):
    lo,hi=mat.indptr[j:j+2]
    values=np.concatenate((mat.indices[lo:hi],mat.data[lo:hi])).astype('<u2')
    raw=values.tobytes()
    path=ROOT/'genes'/f'{j}.bin.gz'
    path.write_bytes(gzip.compress(raw,mtime=0))
    assert gzip.decompress(path.read_bytes())==raw
qc=dict(study='HMBA',source_release=RELEASE,region='VeP',species='human',nuclei=len(cells),genes=len(genes),genes_roundtrip_verified=len(genes),excluded_without_annotation=int((~annotated).sum()),donors=selected.donor_label.value_counts().to_dict(),counts_sum=int(totals.sum()),ambiguous_gene_symbols=int(ambiguous.sum()),normalization='aligned gene counts only')
(ROOT/'qc.json').write_text(json.dumps(qc,indent=2))
print(json.dumps(qc,indent=2),flush=True)
