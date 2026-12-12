"""Build verified expression-based PCA sidecars for VPViz subset UMAP.

Inputs are lossless browser bundles (directory, ZIP, or Pages TAR), or a
cell-by-gene CSR NPZ and its final browser index.json. No embedding coordinates
or cell-type labels are used to choose genes or calculate principal components.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
import zipfile

import numpy as np
import scipy
from scipy import sparse
import sklearn
from sklearn.decomposition import PCA


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')


class Bundle:
    """Read only the requested dataset, including standard Pages ZIP artifacts."""

    def __init__(self, source, dataset):
        self.source = Path(source)
        self.archive = None
        if self.source.is_dir():
            candidates = [self.source, self.source / dataset, self.source / 'data' / dataset]
            roots = [p for p in candidates if (p / 'index.json').is_file()]
            if len(roots) != 1:
                raise ValueError('Expected exactly one dataset directory')
            self.root = roots[0]
            self.prefix = None
            return
        if zipfile.is_zipfile(self.source):
            self.archive = zipfile.ZipFile(self.source)
            names = self.archive.namelist()
            if names == ['artifact.tar']:
                tar_path = self.source.with_suffix('.tar')
                info = self.archive.getinfo('artifact.tar')
                if not tar_path.is_file() or tar_path.stat().st_size != info.file_size:
                    with self.archive.open(info) as inp, tar_path.open('wb') as out:
                        import shutil
                        shutil.copyfileobj(inp, out)
                self.archive.close()
                self.archive = tarfile.open(tar_path, 'r:')
                names = self.archive.getnames()
        else:
            self.archive = tarfile.open(self.source, 'r:*')
            names = self.archive.getnames()
        suffix = f'{dataset}/index.json'
        matches = [n for n in names if n.lstrip('./') == suffix or n.lstrip('./') == 'data/' + suffix]
        if len(matches) != 1:
            raise ValueError(f'Expected exactly one {dataset} manifest in archive')
        self.prefix = matches[0][:-len('index.json')]

    def read(self, path):
        if self.archive is None:
            return (self.root / path).read_bytes()
        name = self.prefix + path
        if isinstance(self.archive, zipfile.ZipFile):
            return self.archive.read(name)
        member = self.archive.getmember(name)
        if not member.isfile():
            raise ValueError(f'Expected regular file: {name}')
        with self.archive.extractfile(member) as stream:
            return stream.read()

    def close(self):
        if self.archive is not None:
            self.archive.close()


def validate_manifest(blob, dataset):
    manifest = json.loads(blob)
    actual = manifest.get('dataset_id', manifest['species'])
    if actual != dataset:
        raise ValueError(f'Dataset identity mismatch: {actual} != {dataset}')
    cells, genes = manifest['cells'], manifest['genes']
    ids = [c['id'] for c in cells]
    if not ids or any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != len(ids):
        raise ValueError('Cell identifiers must be nonempty, unique strings')
    if not genes or len(set(genes)) != len(genes):
        raise ValueError('Gene names must be unique')
    totals = np.asarray(manifest['totals'], dtype=np.float64)
    if len(totals) != len(cells) or not np.all(np.isfinite(totals) & (totals > 0)):
        raise ValueError('Invalid library totals')
    return manifest, totals


def decode_gene(blob, n_cells):
    raw = gzip.decompress(blob)
    if len(raw) % 4:
        raise ValueError('Malformed uint16 sparse gene packet')
    idx, count = np.split(np.frombuffer(raw, dtype='<u2'), 2)
    if np.any(idx >= n_cells) or np.any(count == 0) or np.any(idx[1:] <= idx[:-1]):
        raise ValueError('Invalid sparse indices or counts')
    return idx, count


def select_genes(variance, requested):
    usable = np.flatnonzero(np.isfinite(variance) & (variance > 0))
    ordered = usable[np.argsort(-variance[usable], kind='stable')]
    selected = ordered[:requested]
    if len(selected) < 3:
        raise ValueError('Fewer than three variable genes')
    return selected


def from_bundle(source, dataset, n_features):
    bundle = Bundle(source, dataset)
    try:
        manifest_blob = bundle.read('index.json')
        manifest, totals = validate_manifest(manifest_blob, dataset)
        if manifest['encoding'] != 'u16-gzip':
            raise ValueError('Only lossless raw uint16 gene packets are supported')
        n, p = len(totals), len(manifest['genes'])
        variance = np.zeros(p, dtype=np.float64)
        reconstructed = np.zeros(n, dtype=np.uint64)
        for j in range(p):
            idx, counts = decode_gene(bundle.read(f'genes/{j}.bin.gz'), n)
            reconstructed[idx] += counts
            values = np.log1p(10000.0 * counts / totals[idx])
            variance[j] = max(0.0, np.dot(values, values) / n - (values.sum() / n) ** 2)
            if j % 5000 == 0:
                print(f'{dataset}: verified and ranked {j}/{p} genes', flush=True)
        if not np.array_equal(reconstructed, totals):
            raise ValueError('Decoded counts do not reproduce source library totals')
        selected = select_genes(variance, n_features)
        columns, rows, indptr = [], [], [0]
        for j in selected:
            idx, counts = decode_gene(bundle.read(f'genes/{int(j)}.bin.gz'), n)
            rows.append(idx.astype(np.int32))
            columns.append(np.log1p(10000.0 * counts / totals[idx]))
            indptr.append(indptr[-1] + len(idx))
        normalized = sparse.csc_matrix((np.concatenate(columns), np.concatenate(rows),
                                        np.asarray(indptr)), shape=(n, len(selected)))
        return manifest_blob, manifest, normalized, selected, variance
    finally:
        bundle.close()


def from_csr(matrix, manifest_blob, dataset, n_features):
    manifest, totals = validate_manifest(manifest_blob, dataset)
    matrix = matrix.tocsr(copy=False)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    if matrix.shape != (len(totals), len(manifest['genes'])):
        raise ValueError('Matrix shape does not match ordered browser manifest')
    if not np.all(np.isfinite(matrix.data) & (matrix.data > 0) & (matrix.data == np.floor(matrix.data))):
        raise ValueError('Expected raw, positive integer counts')
    if not np.array_equal(np.asarray(matrix.sum(axis=1)).ravel(), totals):
        raise ValueError('Matrix counts do not reproduce source library totals')
    normalized = matrix.astype(np.float64).multiply((10000.0 / totals)[:, None]).tocsr()
    normalized.data = np.log1p(normalized.data)
    means = np.asarray(normalized.mean(axis=0)).ravel()
    variance = np.maximum(0.0, np.asarray(normalized.power(2).mean(axis=0)).ravel() - means ** 2)
    selected = select_genes(variance, n_features)
    return manifest_blob, manifest, normalized[:, selected].tocsc(), selected, variance


def write_features(inputs, output, dataset, n_components=30, source_url=None, source_artifact=None):
    manifest_blob, manifest, normalized, selected, variance = inputs
    n = normalized.shape[0]
    components = min(n_components, n - 1, normalized.shape[1] - 1)
    if components < 2:
        raise ValueError('Insufficient cells or variable features for PCA')
    print(f'{dataset}: fitting {components} centered PCs on {n} cells and {len(selected)} variable genes', flush=True)
    model = PCA(n_components=components, svd_solver='arpack', random_state=42)
    scores = model.fit_transform(normalized)
    if scores.shape != (n, components) or not np.isfinite(scores).all():
        raise ValueError('PCA returned invalid scores')
    scores = np.asarray(scores, dtype='<f4', order='C')
    binary = scores.tobytes(order='C')
    compressed = gzip.compress(binary, compresslevel=6, mtime=0)
    ids = [c['id'] for c in manifest['cells']]
    meta = {
        'schema': 1, 'dataset_id': dataset, 'n_cells': n, 'n_components': components,
        'dtype': 'float32-le', 'file': 'pca.f32.gz', 'sha256': digest(binary),
        'compressed_sha256': digest(compressed), 'cell_ids_sha256': digest(compact(ids)),
        'source_manifest_sha256': digest(manifest_blob),
        'normalization': 'log1p(CP10K)',
        'denominator': 'Exact library totals in the source browser manifest; all genes in that matrix',
        'source_units': manifest.get('units'),
        'feature_selection': f'Top {len(selected)} genes by population variance after log1p(CP10K)',
        'feature_genes': len(selected), 'source_genes': len(manifest['genes']),
        'pca': 'centered, unscaled', 'pca_solver': 'ARPACK', 'random_state': 42,
        'feature_gene_indices': selected.astype(int).tolist(),
        'feature_gene_names': [manifest['genes'][i] for i in selected],
        'explained_variance_ratio': model.explained_variance_ratio_.tolist(),
        'singular_values': model.singular_values_.tolist(),
        'fit_scope': 'All cells in this source dataset; subset UMAP reuses these expression-derived PCs',
        'counts_reconstructed_and_verified': True,
        'software': {'numpy': np.__version__, 'scipy': scipy.__version__, 'scikit-learn': sklearn.__version__},
    }
    if source_url:
        meta['source_manifest_url'] = source_url
    if source_artifact:
        meta['source_artifact'] = source_artifact
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'pca.f32.gz').write_bytes(compressed)
    (output / 'index.json').write_bytes(compact(meta))
    # Verify storage round trip, dimensions, row identity and actual variance.
    restored = np.frombuffer(gzip.decompress((output / 'pca.f32.gz').read_bytes()), dtype='<f4').reshape(n, components)
    if not np.array_equal(scores, restored):
        raise ValueError('Float32 feature round-trip mismatch')
    report = {'dataset_id': dataset, 'cells': n, 'components': components, 'selected_genes': len(selected),
              'compressed_bytes': len(compressed), 'source_manifest_sha256': meta['source_manifest_sha256'],
              'cell_ids_sha256': meta['cell_ids_sha256'], 'pca_sha256': meta['sha256'],
              'explained_variance_fraction': float(model.explained_variance_ratio_.sum()),
              'max_absolute_component_mean': float(np.abs(scores.mean(axis=0, dtype=np.float64)).max()),
              'finite': bool(np.isfinite(restored).all()), 'exact_float32_roundtrip': True,
              'raw_count_totals_verified': True}
    (output / 'validation.json').write_bytes(compact(report))
    print(json.dumps(report), flush=True)
    return meta, report


def build_from_csr(matrix, manifest_blob, output, dataset, n_features=2000, n_components=30, **provenance):
    return write_features(from_csr(matrix, manifest_blob, dataset, n_features), output, dataset,
                          n_components=n_components, **provenance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--source', type=Path, help='Existing browser directory or ZIP/TAR artifact')
    parser.add_argument('--matrix', type=Path, help='Ordered raw count CSR/CSC NPZ')
    parser.add_argument('--manifest', type=Path, help='Exact final browser manifest for --matrix')
    parser.add_argument('--features', type=int, default=2000)
    parser.add_argument('--components', type=int, default=30)
    parser.add_argument('--source-url')
    parser.add_argument('--artifact-provenance', type=Path, help='JSON with source artifact ID, run and digest')
    args = parser.parse_args()
    if bool(args.source) == bool(args.matrix) or (args.matrix and not args.manifest):
        parser.error('Specify either --source or both --matrix and --manifest')
    provenance = json.loads(args.artifact_provenance.read_bytes()) if args.artifact_provenance else None
    inputs = (from_bundle(args.source, args.dataset, args.features) if args.source else
              from_csr(sparse.load_npz(args.matrix), args.manifest.read_bytes(), args.dataset, args.features))
    write_features(inputs, args.output, args.dataset, n_components=args.components,
                   source_url=args.source_url, source_artifact=provenance)


if __name__ == '__main__':
    main()
