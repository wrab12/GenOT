# GenOT: Generative optimal transport enables spatiotemporal interpolation and generation in cross-platform spatial transcriptomics

## Introduction
Spatial transcriptomics (ST) technologies have revolutionized the analysis of spatial gene expression patterns within tissues. However, existing computational methods still face challenges in integrating spatial information and generating cross-heterogeneous sample data. To address this, we developed GenOT - a spatial data generation framework based on graph self-supervised contrastive learning and optimal transport theory. The framework employs a multimodal feature learning architecture to dynamically identify important genes  and hierarchically aggregate spatial neighborhood information, achieving high-precision spatial domain clustering and biologically interpretable feature extraction. The core innovation of GenOT lies in introducing an optimal transport barycenter-based interpolation algorithm, which mathematically models cross-sample spatial distribution differences to reconstruct spatiotemporal continuous gene expression dynamics. Experiments on multiple datasets including human dorsolateral prefrontal cortex (10x visium), mouse embryonic development (Stereo-seq), and olfactory bulb/hippocampal tissues (Slide-seqV2) demonstrate that GenOT significantly outperforms existing methods in spatial domain identification, cross-technology platform integration, and developmental trajectory reconstruction. This provides an innovative tool for tissue structure analysis at single-cell resolution and developmental process modeling.
![image](https://raw.githubusercontent.com/wrab12/GenOT/main/GenOT.jpg)

## Updates

- **Version 1.1.0**:
  - `genot.interpolate(slice1, slice2)` generates the slice between two slices in one call, using all cells.
  - The spatial graphs are sparse: two slices of 50,000 cells need 1.3 GB of GPU memory.
  - `pip` installs everything for the main functions. R, somoclu, PASTE2 and plotly are optional.
- **Dec 2026**: chunked OT for large slices. `interpolate_barycenter(..., block_size=500)` in `GenOT/OTutils.py` runs the interpolation OT inside paired spatial blocks in parallel, so slices with 10,000+ cells take under a minute per interpolated slice (see Tutorial 9).

## Repository Structure

```
GenOT/
├── GenOT/                  # Core Python package
│   ├── __init__.py         # Package entry point; exports Encoder / DualEncoder / Decoder / interpolate, etc.
│   ├── genot.py            # Main classes: Encoder (single-slice representation), DualEncoder (dual-slice integration), Decoder (embedding → expression reconstruction), interpolate (one-call slice interpolation)
│   ├── model.py            # Network modules: K-hop aggregation (CombUnweighted), MGCN/MGCN2, Discriminator, AvgReadout
│   ├── preprocess.py       # Preprocessing: normalization, KNN graph construction, contrastive labels, PCA features, adjacency normalization
│   ├── OTutils.py          # Optimal transport: FGW barycenter interpolation, EMD transport plans, mapping expression back to target coordinates
│   ├── utils.py            # Clustering (mclust/leiden, etc.), spatial alignment (PASTE2/ICP), marker-gene color alignment
│   ├── plotting.py         # Visualization functions
│   └── somde/              # Bundled SOMDE (spatially variable gene detection)
│
├── Tutorial/               # 9 Jupyter tutorials reproducing the paper's experiments
│   ├── Tutorial 1_DLPFC.ipynb                          # Spatial domain identification (10x Visium)
│   ├── Tutorial 2_MOSTA.ipynb                          # Spatial domain identification (Stereo-seq)
│   ├── Tutorial 3_Mouse_Hippocampus.ipynb             # Mouse hippocampus
│   ├── Tutorial 4_Mouse_Olfactory(...).ipynb          # Olfactory bulb (Stereo-seq & Slide-seqV2)
│   ├── Tutorial 5_Mouse_Brain_Merge_...ipynb          # Anterior–posterior brain slice merging
│   ├── Tutorial 6_DLPFC_interpolation.ipynb           # Spatiotemporal interpolation
│   ├── Tutorial 7_MOSTA_integration.ipynb             # Cross-slice integration
│   ├── Tutorial 8_Diff_Tech_MOSTA_integration.ipynb   # Cross-platform integration
│   └── Tutorial 9_Chunked_OT.ipynb                    # Chunked OT for large slices
│
├── Data/                   # Data instructions (no actual data; download links only)
│   └── README.md
│
├── docs/                   # Sphinx documentation source for the ReadTheDocs site
│   ├── source/
│   ├── Figures/
│   └── ...
│
├── GenOT.jpg               # Model overview figure (referenced in README)
├── pyproject.toml          # Package metadata and dependencies
├── requirements.txt        # Pinned package versions for Python 3.9
├── smoke_test.py           # End-to-end integration smoke test on synthetic data
├── readthedocs.yaml        # ReadTheDocs build configuration
├── LICENSE                 # MIT license
└── README.md
```

## Installation

GenOT runs on Python 3.9–3.12.

```bash
conda create -n GenOT python=3.11
conda activate GenOT
pip install git+https://github.com/wrab12/GenOT.git
```

This also installs PyTorch. For a specific CUDA version, install `torch` first with the command from the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

Some functions use extra packages:

| Function | Packages |
|---|---|
| `clustering(method='mclust')`, the method used in the paper | `conda install -c conda-forge r-base r-mclust`, then `pip install "rpy2>=3.5,<3.6"` |
| `find_hvg_somde` | `conda install -c conda-forge somoclu` |
| `PASTE2_align_spatial_data` | `pip install paste2` |
| `plot_gene_flow` | `pip install plotly` |

To run the tutorials, install everything from a clone of the repository:

```bash
git clone https://github.com/wrab12/GenOT
cd GenOT
conda install -c conda-forge r-base r-mclust somoclu
pip install -e ".[all]"
```

## Quick start

GenOT reads `AnnData` objects with raw counts in `adata.X` and the xy coordinates of the cells or spots in `adata.obsm["spatial"]`.

**Spatial domains of one slice**

```python
import scanpy as sc
from GenOT import genot, clustering

adata = sc.read_h5ad("slice.h5ad")
adata = genot.Encoder(adata, device="cuda").train_encoder()   # or device="cpu"
clustering(adata, n_clusters=7, method="gaussian_mixture")    # or method="mclust"

sc.pl.embedding(adata, basis="spatial", color="domain")
```

The embedding is in `adata.obsm["emb"]` and the domains are in `adata.obs["domain"]`.

**The slice between two slices**

```python
import scanpy as sc
from GenOT import genot
from GenOT.utils import align_spatial_coords

slice1, slice2 = sc.read_h5ad("slice1.h5ad"), sc.read_h5ad("slice2.h5ad")

# the same genes in the same order; Tutorials 6-9 use the marker genes of every region
genes = slice1.var_names.intersection(slice2.var_names)
slice1, slice2 = slice1[:, genes].copy(), slice2[:, genes].copy()

# one coordinate frame
slice2.obsm["spatial"] = align_spatial_coords(slice1.obsm["spatial"], slice2.obsm["spatial"], area_ratio_threshold=1)

middle = genot.interpolate(slice1, slice2)
```

`middle` is an `AnnData` with the generated expression in `X` and the coordinates in `obsm["spatial"]`. `t` sets the position between the slices (0.5 is the middle) and `n_cells` the number of generated cells.

## Testing

The smoke test runs spatial domain identification and interpolation end-to-end on a small synthetic dataset. Run it in a clone of the repository:

```bash
python smoke_test.py --core   # without R and somoclu
python smoke_test.py          # with all optional packages
```

A successful run prints `[smoke] ALL PASS` and exits with code 0.

## Datasets

- Download all datasets from this [Google Drive link](https://drive.google.com/drive/folders/1Id4p7bpOruKgPL-sy2iT72D13P2H_w9P?usp=drive_link).


## Documentation

See detailed documentation and examples at [https://GenOT.readthedocs.io/en/latest/index.html](https://GenOT.readthedocs.io/en/latest/index.html).

## Acknowledgements
We thank the developers of GraphST ([GitHub](https://github.com/JinmiaoChenLab/GraphST)), Somde ([GitHub](https://github.com/WhirlFirst/somde)), Paste2 ([GitHub](https://github.com/raphael-group/paste2)), and POT ([GitHub](https://github.com/PythonOT/POT)) for their valuable tools and resources.

## License

This project is licensed under the MIT License. See the [LICENSE](https://github.com/wrab12/GenOT/blob/main/LICENSE) file for details.

## Citation

Wang, R., Liu, X., Zhuo, L. et al. GenOT: generative optimal transport enables spatiotemporal interpolation and generation in cross-platform spatial transcriptomics. *Genome Biology* **27** (2026). https://doi.org/10.1186/s13059-026-04166-z

```bibtex
@article{wang2026genot,
  title   = {GenOT: generative optimal transport enables spatiotemporal interpolation and generation in cross-platform spatial transcriptomics},
  author  = {Wang, Rui and Liu, Xinxin and Zhuo, Linlin and Zhou, Zhecheng and Xu, Junlin and Zou, Quan and Fu, Xiangzheng},
  journal = {Genome Biology},
  volume  = {27},
  year    = {2026},
  doi     = {10.1186/s13059-026-04166-z}
}
```
