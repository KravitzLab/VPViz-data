"""Numerical and integrity checks for expression-derived UMAP feature sidecars."""
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy import sparse

from prepare_umap_features import build_from_csr, compact, from_bundle, from_csr, write_features


class FeaturesTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(12)
        self.counts = rng.poisson(np.arange(1, 10), size=(18, 9)).astype(np.uint16)
        self.counts[self.counts < 2] = 0
        self.manifest = {'species': 'test', 'encoding': 'u16-gzip',
                         'genes': [f'g{i}' for i in range(9)],
                         'cells': [{'id': f'célula-{i}', 'x': float(i), 'y': -float(i)} for i in range(18)],
                         'totals': self.counts.sum(axis=1).tolist()}
        self.blob = compact(self.manifest)

    def test_sparse_pca_matches_independent_dense_svd(self):
        normalized = np.log1p(self.counts.astype(float) * 10000 / self.counts.sum(axis=1)[:, None])
        expected_features = np.argsort(-normalized.var(axis=0), kind='stable')[:6]
        centered = normalized[:, expected_features] - normalized[:, expected_features].mean(axis=0)
        u, s, vt = np.linalg.svd(centered, full_matrices=False)
        expected_scores = u[:, :3] * s[:3]
        with tempfile.TemporaryDirectory() as tmp:
            meta, report = build_from_csr(sparse.csr_matrix(self.counts), self.blob, tmp, 'test', 6, 3)
            actual = np.frombuffer(gzip.decompress((Path(tmp) / 'pca.f32.gz').read_bytes()), '<f4').reshape(18, 3)
            # Gram matrices are invariant to otherwise arbitrary component signs.
            np.testing.assert_allclose(actual @ actual.T, expected_scores @ expected_scores.T, rtol=1e-5, atol=2e-5)
            self.assertEqual(meta['feature_gene_indices'], expected_features.tolist())
            self.assertEqual(meta['source_manifest_sha256'], hashlib.sha256(self.blob).hexdigest())
            self.assertEqual(meta['cell_ids_sha256'], hashlib.sha256(compact([c['id'] for c in self.manifest['cells']])).hexdigest())
            self.assertTrue(report['raw_count_totals_verified'])

    def test_bundle_and_csr_agree_without_using_xy_or_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'test'
            (root / 'genes').mkdir(parents=True)
            (root / 'index.json').write_bytes(self.blob)
            for j in range(self.counts.shape[1]):
                idx = np.flatnonzero(self.counts[:, j])
                raw = np.concatenate([idx, self.counts[idx, j]]).astype('<u2').tobytes()
                (root / 'genes' / f'{j}.bin.gz').write_bytes(gzip.compress(raw))
            bundle = from_bundle(root, 'test', 6)
            altered = dict(self.manifest, cells=[dict(c, x=999, y=0, cluster='different') for c in self.manifest['cells']])
            matrix = from_csr(sparse.csr_matrix(self.counts), compact(altered), 'test', 6)
            np.testing.assert_array_equal(bundle[3], matrix[3])
            np.testing.assert_allclose(bundle[2].toarray(), matrix[2].toarray(), rtol=1e-12)
            # A corrupt raw count must fail against the independent manifest totals.
            raw = np.array([0, 60000], dtype='<u2').tobytes()
            (root / 'genes' / '0.bin.gz').write_bytes(gzip.compress(raw))
            with self.assertRaisesRegex(ValueError, 'library totals'):
                from_bundle(root, 'test', 6)

    def test_wrong_identity_or_totals_rejected(self):
        with self.assertRaisesRegex(ValueError, 'identity'):
            from_csr(sparse.csr_matrix(self.counts), self.blob, 'another-dataset', 6)
        corrupt = dict(self.manifest, totals=[n + 1 for n in self.manifest['totals']])
        with self.assertRaisesRegex(ValueError, 'library totals'):
            from_csr(sparse.csr_matrix(self.counts), compact(corrupt), 'test', 6)
        duplicate = dict(self.manifest, cells=[{'id': 'same'} for _ in self.manifest['cells']])
        with self.assertRaisesRegex(ValueError, 'unique'):
            from_csr(sparse.csr_matrix(self.counts), compact(duplicate), 'test', 6)


if __name__ == '__main__':
    unittest.main()
