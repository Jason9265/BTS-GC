# BTS-GC: Barycenter-Tempered Subspace Geodesic Calibration for Frozen Remote Sensing Foundation Models

Official PyTorch / NumPy implementation and deterministic 5-seed benchmark split indices for:

> **Barycenter-Tempered Subspace Geodesic Calibration for Long-Tailed Recognition with Frozen Remote Sensing Foundation Models**  
> **Jiansong Feng**  
> *School of Intelligent Engineering, Fuzhou University of International Studies and Trade, Fuzhou 350202, Fujian, China*  
> ORCID: [`0009-0006-9932-3695`](https://orcid.org/0009-0006-9932-3695)

---

## Overview

Adapting frozen remote sensing foundation models (RSFMs) enables low-memory synthetic aperture radar (SAR) and hyperspectral image (HSI) recognition under steep Pareto class imbalance. However, applying Euclidean oversampling (`SMOTE`, `ADASYN`, `SVM-SMOTE`) or standard empirical ZCA whitening directly to frozen RSFM embeddings suffers from three geometric failure modes:

1. **Singular-Value Spectrum Collapse**: Top-10% principal axes absorb `92.8%–100.0%` of variance across `DOFA-Base`, `DOFA-Large`, `SSL4EO-S1`, `DeCUR-SAR`, and `HyperFree`, compressing participation effective rank to `1.1–16.5` of `768–2048` channels (`d_eff / D = 0.14%–1.22%`), which BTS-GC subspace whitening expands by `3.6×–26.5×` in `d_eff` (`d_eff / r = 1.2%–42.5%`).
2. **Head-Biased Spherical Pole Collapse**: Empirical-mean full-dimensional ZCA centers at head-dominated means and inflates `>1500` nullspace/clutter axes under `N < D` scarcity and radar depression shifts (`17° -> 30°`).
3. **Cross-Boundary Covariance Leakage**: Naive head-to-tail tangent covariance transfer injects up to `37.52%` of synthetic variance directly toward rival class prototypes.

![Geometric Audit](paper/figures/fig1_spectrum_collapse_multibackbone.png)

**BTS-GC** resolves all three failure modes in `1.1–3.8 s` on a consumer 8 GB GPU (`5.1×–6.5×` faster end-to-end than full-dimensional Mahalanobis classifiers, `>13×` per single fit, with `98.9%` fewer head parameters than nonlinear MLPs):
- **Barycenter-Tempered Intra-Class Wiener Subspace Whitening (`bts_gc/whitener.py`)**: Maps $\mathbb{R}^D \to \mathbb{S}^{r-1}$ in $\mathcal{O}(N^2 D)$ via thin SVD anchored at the unbiased class-balanced prototype barycenter $\bar{\bm{x}}_{\mathrm{bal}}$ with validation-selected exponent $\gamma \in \{0.70, 1.00\}$.
- **Exact Isometric Givens Parallel Transport & Boundary-Orthogonal Safeguard (`bts_gc/geodesic.py`)**: Transports head tangent covariances via exact rank-2 Givens rotations paired with a rival-subspace orthogonal projector $P_{U_k^\perp}$ (`0.00%` rival leakage).
- **Unified Closed-Form MGF & Midpoint-Transported Resampling (`bts_gc/classifier.py`)**: Supports both `BTS-GC-MGF` and `BTS-GC-Sample` under strict single-layer cosine parity (`q = 0`).

![Cross-Domain Results](paper/figures/fig2_multibackbone_sar_hsi_comparison.png)

![Sensitivity and De-Bundled Attribution](paper/figures/fig3_subspace_and_imbalance_sensitivity.png)

![Spatially Disjoint HSI Cartography](paper/figures/fig4_hsi_disjoint_cartography.png)

---

## Repository Structure

```text
BTS-GC/
├── bts_gc/                          # Core modular Python package
│   ├── whitener.py                  # Class-barycenter thin-SVD Wiener subspace whitening (Eq. 1)
│   ├── geodesic.py                  # Exact Givens parallel transport & P_{U_k^\perp} safeguard (Eqs. 2-3)
│   ├── classifier.py                # BTS-GC-MGF & midpoint-transported BTS-GC-Sample (Eq. 4)
│   ├── baselines.py                 # 3-layer (2-hidden-layer) MLP, SMOTE/ADASYN/SVM-SMOTE, and FeCAM baselines
│   ├── splits.py                    # Deterministic 5-seed long-tail & 7-px guard-band disjoint HSI splits
│   └── extractors.py                # VRAM-safe (<3.5 GB) frozen RSFM feature & Z_phys extractors
├── scripts/
│   ├── quick_demo.py                # 5-second standalone geometric & algorithmic verification (no downloads needed)
│   ├── download_assets.py           # Automated dataset & RSFM checkpoint downloader
│   ├── extract_features.py          # Frozen RSFM embedding + physical observable extractor
│   ├── export_split_indices.py      # Deterministic 5-seed split index exporter
│   ├── run_benchmarks.py            # Full 5-seed cross-domain benchmark, 8-stage ablation & sensitivity suite
│   └── plot_figures.py              # One-click reproduction of all 4 figures (Fig. 1 - Fig. 4, 400-DPI PNG + PDF)
├── splits/
│   ├── benchmark_splits_5seeds.npz  # Exact 5-seed (42, 1024, 2025, 2026, 777) train/val/test split indices
│   └── splits_manifest.json         # Per-benchmark sample counts, imbalance factors, and split summary
├── results/
│   ├── bts_gc_grsl_results.json                    # Verified 5-seed Table I/II & sensitivity results across 5 RSFMs x 5 benchmarks
│   ├── w1_peer_review_supplement_results.json      # Post-whitening effective rank, de-bundled S4a/S4b & zero-val audit JSON
│   └── fig4_indian_pines_disjoint_seed777_maps.npz # Median-seed (777) AVIRIS Indian Pines disjoint split & ROI error maps
└── paper/
    ├── W1_SP_BOGC_IEEE_GRSL.tex     # Self-contained IEEE GRSL LaTeX manuscript
    ├── W1_SP_BOGC_IEEE_GRSL.pdf     # Compiled 5-page PDF manuscript
    ├── references.bib               # Verified BibTeX references
    └── figures/                     # 400-DPI PNG and vector PDF publication figures
```

---

## Quick Start

### 1. Installation

```bash
pip install -r requirements.txt
```

### 2. Instant 5-Second Geometric & Pipeline Verification (No Downloads Needed)

Verify exact Givens transport tangency/isometry (`~1e-15`), boundary-orthogonal leakage elimination (`0.00%`), and `BTS-GC` calibration on CPU or GPU immediately after cloning:

```bash
python scripts/quick_demo.py
```

Regenerate all 4 publication figures (`Fig. 1`–`Fig. 4`, `400-DPI PNG + Vector PDF`, Type 42 TrueType fonts) in one command directly from the archived results (no external downloads required; pass `--recompute-fig4 --data-dir ./data --cache-dir ./cache` to recompute Fig. 4 predictions live from raw AVIRIS matrices):

```bash
python scripts/plot_figures.py
```

### 3. Full Benchmark Reproduction on Frozen RSFMs

1. **Clone official upstream model definitions for `DOFA` and `HyperFree`** (`SSL4EO-S1` and `DeCUR-SAR` use `timm` directly):
   ```bash
   mkdir -p third_party
   git clone https://github.com/zhu-xlab/DOFA.git third_party/DOFA
   git clone https://github.com/JingtaoLi22/HyperFree.git third_party/HyperFree
   ```
2. **Download public datasets (`OpenSARShip`, `MSTAR`, `Indian Pines`, `PaviaU`) and frozen RSFM checkpoints**:
   ```bash
   python scripts/download_assets.py --data-dir ./data --models-dir ./checkpoints
   ```
3. **Extract frozen RSFM embeddings and training-only physical observables**:
   ```bash
   python scripts/extract_features.py --data-dir ./data --models-dir ./checkpoints --cache-dir ./cache
   ```
4. **Run all 5-seed cross-domain evaluations (`{42, 1024, 2025, 2026, 777}`)**:
   ```bash
   python scripts/run_benchmarks.py --cache-dir ./cache --data-dir ./data --out ./results/bts_gc_grsl_results.json
   ```

---

## Deterministic 5-Seed Split Indices

All exact train/validation/test index arrays across the 5 random seeds (`{42, 1024, 2025, 2026, 777}`), including the 7-pixel Chebyshev guard-band spatially disjoint HSI splits (`IndianPines_Disjoint_Guard7px` and `PaviaU_Disjoint_Guard7px`), are archived in [`splits/benchmark_splits_5seeds.npz`](splits/benchmark_splits_5seeds.npz) and documented in [`splits/splits_manifest.json`](splits/splits_manifest.json).

```python
import numpy as np
splits = np.load("splits/benchmark_splits_5seeds.npz")
train_idx = splits["IndianPines_Disjoint_Guard7px__seed42__train_idx"]
val_idx   = splits["IndianPines_Disjoint_Guard7px__seed42__val_idx"]
test_idx  = splits["IndianPines_Disjoint_Guard7px__seed42__test_idx"]
```

---

## Citation

```bibtex
@article{feng2026btsgc,
  author  = {Feng, Jiansong},
  title   = {Barycenter-Tempered Subspace Geodesic Calibration for Long-Tailed Recognition with Frozen Remote Sensing Foundation Models},
  journal = {IEEE Geoscience and Remote Sensing Letters},
  year    = {2026}
}
```

## License

Released under the [MIT License](LICENSE).
