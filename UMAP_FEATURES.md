# Expression features for subset UMAP

The `embeddings/<dataset>/umap/` directories contain 30 expression-derived
principal components for every cell in the corresponding source dataset. VPViz
uses the rows for the retained cells to fit a new UMAP after slicing. The
published/source UMAP coordinates remain available for reset.

## What is calculated

1. Decode the original lossless per-gene count packets and reconstruct every
   cell's library total. Fail if reconstructed totals differ from the manifest.
2. Normalize each count by its original library total, multiply by 10,000,
   and apply `log1p`. All genes in that source matrix remain in the denominator.
   The HMBA matrix contains aligned genes; these totals are not advertised as
   whole-transcriptome totals.
3. Select the 2,000 genes with the largest population variance in normalized
   expression. Ties follow source gene order. Cell labels, original UMAP
   coordinates, and user-selected display genes do not enter feature selection.
4. Calculate 30 centered principal components with ARPACK, seed 42, without
   scaling individual genes to unit variance. Save cell-by-component scores as
   little-endian float32, row-major, compressed with gzip.

The PCA basis is fitted once to all cells in that individual dataset. Clicking
**Recompute UMAP** fits the UMAP graph and coordinates to the retained cells
using this fixed basis. It does not redo variable-gene selection, normalize
across studies, discover cell types, or establish cross-species homology.

## Identity and integrity

Each `index.json` records the source dataset, cell count, ordered selected
genes, numerical-library versions, source artifact provenance, and hashes of:

- The exact source `index.json` bytes.
- The compact UTF-8 JSON array of ordered source cell IDs (`ensure_ascii=False`).
- The compressed and decompressed PCA bytes.

The app must refuse a mismatched feature payload. This prevents a valid PCA
array for one source revision from being silently attached to another set or
order of cells. Original gene counts, source labels, library totals and
embedding coordinates are not altered by these sidecars.

## Reproduce and verify

`tools/prepare_umap_features.py` accepts the existing dataset directory, a
dataset ZIP artifact, a Pages ZIP/TAR artifact, or a raw count CSR NPZ paired
with the exact final browser manifest. For example:

```sh
python tools/prepare_umap_features.py \
  --dataset mouse --source mouse.zip \
  --output embeddings/mouse/umap \
  --source-url https://kravitzlab.github.io/VPViz-data/data/mouse/index.json
python tools/test_umap_features.py
python tools/verify_umap_features.py --root embeddings
```

For a newly prepared dataset:

```sh
python tools/prepare_umap_features.py \
  --dataset hmba_macaque --matrix counts.npz --manifest data/hmba_macaque/index.json \
  --output embeddings/hmba_macaque/umap \
  --source-url https://kravitzlab.github.io/VPViz-HMBA/data/hmba_macaque/index.json
```

The independent numerical test compares the sparse PCA result with a dense
SVD, verifies that old coordinates and labels do not affect features, and
rejects corrupt counts, wrong dataset identities and duplicate cell IDs.
The release validator verifies each feature payload against the exact current
production manifest. Reproduction uses NumPy 2.3.5, SciPy 1.17.0 and
scikit-learn 1.8.0; floating-point implementations may change component signs
or tiny rounding details without changing PCA geometry.

## Publication

`publish-embeddings.yml` preserves the three previously verified Yang/Fang
datasets from their original build artifacts and adds these small sidecars.
Human, Ottenheimer and HMBA macaque count matrices remain on their existing
hosts. The original data release marker remains compatible. Publication is
limited to `main`, shares the existing Pages concurrency group, and refuses
an assembled site at or above 1 GB.

Source expression licenses and attributions continue to apply. In particular,
HMBA-derived features retain the source CC BY-NC 4.0 terms. Each sidecar links
its exact source manifest and records the source archive when applicable.
