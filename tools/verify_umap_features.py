"""Independently verify published PCA sidecars against exact source cell manifests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def verify(root, dataset, manifest_root=None):
    directory = root / dataset / 'umap'
    meta = json.loads((directory / 'index.json').read_bytes())
    if meta.get('schema') != 1 or meta.get('dataset_id') != dataset:
        raise ValueError(f'{dataset}: incompatible feature identity or schema')
    if meta.get('dtype') != 'float32-le' or meta.get('file') != 'pca.f32.gz':
        raise ValueError(f'{dataset}: unsupported encoding or feature filename')
    if manifest_root:
        blob = (manifest_root / dataset / 'index.json').read_bytes()
    else:
        url = meta['source_manifest_url']
        if not url.startswith('https://kravitzlab.github.io/VPViz') or not url.endswith(f'/data/{dataset}/index.json'):
            raise ValueError(f'{dataset}: unexpected source URL')
        req = urllib.request.Request(url, headers={'User-Agent': 'VPViz-feature-validation/1.0'})
        with urllib.request.urlopen(req, timeout=90) as response:
            blob = response.read()
    if sha(blob) != meta['source_manifest_sha256']:
        raise ValueError(f'{dataset}: source manifest changed; regenerate features before publication')
    source = json.loads(blob)
    if source.get('dataset_id', source['species']) != dataset:
        raise ValueError(f'{dataset}: source dataset identity mismatch')
    ids = [c['id'] for c in source['cells']]
    if len(set(ids)) != len(ids):
        raise ValueError(f'{dataset}: duplicate cell identifiers')
    id_blob = json.dumps(ids, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    if sha(id_blob) != meta['cell_ids_sha256']:
        raise ValueError(f'{dataset}: cell ordering mismatch')
    n, dimensions = meta['n_cells'], meta['n_components']
    if n != len(ids) or dimensions != 30:
        raise ValueError(f'{dataset}: expected all cells and 30 components')
    compressed = (directory / meta['file']).read_bytes()
    if sha(compressed) != meta['compressed_sha256']:
        raise ValueError(f'{dataset}: compressed feature hash mismatch')
    raw = gzip.decompress(compressed)
    if len(raw) != n * dimensions * 4 or sha(raw) != meta['sha256']:
        raise ValueError(f'{dataset}: feature length or decompressed hash mismatch')
    values = np.frombuffer(raw, dtype='<f4').reshape(n, dimensions)
    if not np.isfinite(values).all() or np.any(values.var(axis=0) <= 0):
        raise ValueError(f'{dataset}: nonfinite or constant principal components')
    if np.abs(values.mean(axis=0, dtype=np.float64)).max() >= 1e-4:
        raise ValueError(f'{dataset}: PCA scores are not centered')
    indices = meta['feature_gene_indices']
    if len(indices) != len(set(indices)) or len(indices) != meta['feature_genes']:
        raise ValueError(f'{dataset}: duplicate or missing selected genes')
    if [source['genes'][i] for i in indices] != meta['feature_gene_names']:
        raise ValueError(f'{dataset}: selected gene names or order mismatch')
    if not meta['counts_reconstructed_and_verified']:
        raise ValueError(f'{dataset}: count reconstruction was not verified')
    report = {'dataset_id': dataset, 'cells': n, 'components': dimensions,
              'compressed_bytes': len(compressed), 'source_manifest_sha256': sha(blob),
              'cell_ids_sha256': sha(id_blob), 'pca_sha256': sha(raw)}
    print(json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('embeddings'))
    parser.add_argument('--manifest-root', type=Path, help='Local exact source manifests; omit to verify production')
    parser.add_argument('--required', nargs='+')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    found = sorted(p.parent.parent.name for p in args.root.glob('*/umap/index.json'))
    if args.required and set(found) != set(args.required):
        raise ValueError(f'Expected datasets {sorted(args.required)}, found {found}')
    if not found:
        raise ValueError('No feature sidecars found')
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda d: verify(args.root, d, args.manifest_root), found))
    report = {'schema': 1, 'datasets': results, 'n_cells': sum(d['cells'] for d in results),
              'compressed_bytes': sum(d['compressed_bytes'] for d in results),
              'production_sources_checked': args.manifest_root is None}
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + '\n')
    print(f'Verified {len(results)} feature datasets and {report["n_cells"]:,} ordered cells', flush=True)


if __name__ == '__main__':
    main()
