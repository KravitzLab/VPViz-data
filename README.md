# VPViz data

Static data host for [VPViz](https://kravitzlab.github.io/VPViz/), the ventral pallidum single-nucleus transcriptomics browser.

Source: [Yang L, Fang LZ, et al., Science Advances, 2024](https://doi.org/10.1126/sciadv.adq6017); [GEO GSE277465](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE277465); [data deposit](https://doi.org/10.17632/fyz3cn8r32.3) (CC BY 4.0).

The publishing workflow checks out a pinned VPViz data-preparation revision, generates and validates the three species datasets and publishes the resulting static data files through GitHub Pages. No private data or credentials are required. The browser interface is maintained separately in [KravitzLab/VPViz](https://github.com/KravitzLab/VPViz).

The host also provides verified expression-derived principal components for
recomputing UMAP after slicing a dataset. These small feature files preserve
source cell order and all original counts. See [UMAP_FEATURES.md](UMAP_FEATURES.md)
for the calculation, integrity checks, source provenance and publication process.
