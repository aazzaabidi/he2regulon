# From Histology to Transcription Factor Regulons (`he2regulon`)

Reproducible codebase, full-cohort peer-review-hardened results (`v6`), vector figures, and Elsevier LaTeX manuscript for **From Histology to Transcription Factor Regulons: An Interpretable Framework for Auditing and Building Computational Pathology Classifiers** (targeting *Machine Learning with Applications*, Elsevier).

Evaluated across multi-institutional colorectal carcinoma: **`TCGA-COAD/READ`** discovery ($N = 609$ paired patients, $37$ hospitals, $5$-fold site-disjoint MSI-balanced CV) $\rightarrow$ **`CPTAC-2`** strict zero-shot H&E-only external testing ($N = 106$ patients), using open-access **Phikon-v2** pathology foundation embeddings ($d = 1024$).

---

## Summary of Full-Cohort Results (`v6`, Phikon-v2)

| Stage | Task / Evaluation | TCGA-COAD/READ (5-Fold Site-Disjoint) | CPTAC-2 (Strict Zero-Shot) |
| :--- | :--- | :--- | :--- |
| **Stage 1** | Cross-cohort RNA shift (`rank-ULM` vs. $z$-score) | $\|\Delta\mu\|: 0.858 \to \mathbf{0.437}$, $\sigma$-ratio: $0.648 \to \mathbf{0.915}$ | — |
| **Stage 1** | RNA-Oracle MSI-H AUROC (`100` CollecTRI TFs) | `0.905` `[0.849, 0.966]` | `0.992` `[0.980, 1.000]` |
| **Stage 2** | Visual regulon prediction (`100` TFs, H&E-only) | Median $r = \mathbf{0.439}$, $r_{\text{partial}} = \mathbf{0.304}$ (`100/100 > 0`) | Median $r_{\text{ext}} = \mathbf{0.356}$ (`82/100` CI $> 0$) |
| **Stage 2** | Beyond composition + site (BH-FDR $q<0.05$, clipped $\Delta R^2_+$) | **`46/100`** both (`31` Ridge-only, `4` GBDT-only, `19` neither; Random ctrl: `57/100`, $r=0.320$) | **`38`** overlap Ridge+GBDT & CI $> 0$ (Random $r_{\text{ext}}=0.240$, `62/100`) |
| **Stage 3** | Graded sweep, within-class artifact & Oracle TSS null | Clean ABMIL $\rho_{\text{cond}}^+ = \mathbf{0.789}$ vs. $\gamma=0.8$ (`0.002`) & within-class artifact (`0.107`, $\rho_{\text{audit}}=0.813$ fooled) | — |
| **Stage 3** | Calibrated error dissection (train-prev threshold, cross-fitted RNA) | ABMIL: `120/575` (`20.9%`) → `85` visual (`70.8%`) vs. `35` discordant (`29.2%`); TF-only: `109` (`58.7%` vs. `41.3%`) | — |
| **Stage 4** | **TF-Only Linear CBM** vs. Ensembled ABMIL (**MSI-H**) | **`0.785`** vs. `0.701` ($\Delta = +0.084$, CI `[-0.031, +0.136]`; 3-seed ABMIL `0.683 ± 0.024` → `0.762 ± 0.015` label-free site-$z$) | **`0.936`** vs. `0.931` ($\Delta = +0.006$, CI `[-0.039, +0.069]`; 3-seed ABMIL `0.934 ± 0.001`) |
| **Stage 4** | RNA-Isolation & Representation Controls (**MSI-H**) | Nested-CV Probe `0.786` \| Image-PCA `0.690` \| Permuted-RNA `0.520` \| Random `0.806`$^\star$ \| RNA-PCA **`0.813`**$^\star$ | Nested-CV Probe **`0.858`** ($\Delta=+0.073$ `[+0.012, +0.140]`) \| Image-PCA `0.922` \| Permuted `0.724` |
| **Stage 4** | **TF-Only Linear CBM** vs. Ensembled ABMIL (**Stage III/IV**) | **`0.582`** vs. `0.565` ($\Delta = +0.017$) | **`0.617`** vs. `0.590` ($\Delta = +0.027$) |
| **Stage 4** | Governance & Concept Fidelity (MSI-H) | Combined TF share **`94.1%`**; RNA-Sub **`0.782 -> 0.819`**; weighted $r = 0.454$, unweighted $r = \mathbf{0.341}$, top-5 sign **`80.0%`** | — |

$^\star$Clears $95\%$ CI non-inferiority ($\Delta_{\text{CI,low}} \ge -0.025$) and excludes zero relative to ensembled black-box ABMIL on TCGA.

---

## Repository Structure

```text
he2regulon/
├── data/
│   ├── manifests/          # Verified TCGA-COAD/READ (609 pts) & CPTAC-2 (106 pts) manifests & confounders
│   ├── prior/              # Frozen CollecTRI, DoRothEA A-C, and MSigDB Hallmarks priors
│   └── splits/             # Site-disjoint, MSI-balanced 5-fold CV splits (37 hospitals, zero TSS overlap)
├── src/he2regulon/
│   ├── stage2_disentanglement.py   # Separate R^2_null/R^2_joint, clipped Delta R^2_+, r_partial, matched pairs
│   ├── stage3_audit.py             # Global rho_audit + label-conditioned rho_cond (Fisher-z BC CIs) + discordance
│   └── stage4_model.py             # Cross-fitted linear TF-only CBM, residual extension, weighted & unweighted fidelity
├── scripts/
│   ├── 00_plot_method_figure.py               # Vector Figure 1 (4-stage architecture diagram)
│   ├── 03_download_rna_and_score_regulons.py  # Batch GDC TCGA-CRC bulk RNA-seq download -> .npz
│   ├── 04_fetch_cptac_external.py             # Batch GDC CPTAC-2 bulk RNA-seq download -> .npz
│   ├── 05_extract_wsi_features.py             # [GPU] Parallel-prefetch TCGA .svs -> Phikon-v2 .h5
│   ├── 05b_extract_cptac_wsi_features.py      # [GPU] Parallel-prefetch CPTAC IDC DICOM -> Phikon-v2 .h5
│   ├── 09_stage1_fair_baselines_benchmark.py  # Fair 8-baseline + 50-seed rank-ULM Stage 1 benchmark
│   ├── 10_plot_real_stage1_figures.py         # Real Python-computed Figure 2 & Figure S1
│   ├── 11_run_stages2_3_4_gpu.py              # [GPU] End-to-end Stages 2, 3, and 4 pipeline (v6)
│   ├── 12_plot_real_stages2_3_4_figures.py    # Real Python-computed Figures 3, 4, and 5 (v6)
│   ├── 13_mlwa_sensitivity_and_interventions.py # CPU sensitivity (excl. Fold 0, macro TSS, multicollinearity audit)
│   ├── 14_mlwa_extra_gpu_controls.py          # [GPU] Unified C=0.25 comparative ablation (CollecTRI/Random/PCA) + 3-seed ABMIL + label-free site-z
│   └── 15_mlwa_reviewer2_controls.py          # Stage 2 random-regulon null + RNA-isolation (Nested-CV probe, Image-PCA, Permuted RNA) + artifact audit
├── notebooks/
│   └── he2regulon_kaggle_gpu.ipynb            # Clean Kaggle T4 x2 production notebook (auto-reuses saved .h5)
├── results/
│   ├── stage1_fair_benchmark/                 # Verified Stage 1 JSON/CSV outputs
│   ├── v6_real_results/                       # Verified full-cohort v6 Stages 2-4 JSON/CSV outputs
│   └── figures/                               # Publication vector PDF, SVG, and 2x PNG figures (Figs 1-5 & S1)
└── paper/                                     # Complete Elsevier cas-sc LaTeX manuscript & references.bib
```

---

## Reproducing End-to-End on Kaggle (Recommended)

1. Open [notebooks/he2regulon_kaggle_gpu.ipynb](notebooks/he2regulon_kaggle_gpu.ipynb) on Kaggle with **Accelerator: `GPU T4 x2`** and **Internet: `ON`**.
2. *(Optional fast mode)* If you already extracted `.h5` embeddings in a previous Kaggle notebook version, attach that notebook via **+ Add Input → Your Work** — the notebook automatically detects cached `.h5` and `.npz` files in `/kaggle/input` and completes Stages 2–4 in **~4 minutes**.
3. Run all cells (or **Save Version → Save & Run All**) to produce `v6_real_results.zip`.

---

## Reproducing Locally / On a Linux GPU Server

```bash
git clone https://github.com/aazzaabidi/he2regulon.git
cd he2regulon
sudo apt-get update && sudo apt-get install -y openslide-tools libopenslide-dev
pip install -r requirements_gpu.txt

# 1. Reconstruct bulk RNA-seq caches (~3 min via NCI GDC batch downloads)
python scripts/03_download_rna_and_score_regulons.py --max-samples 0
python scripts/04_fetch_cptac_external.py

# 2. Stream WSIs -> frozen Phikon-v2 .h5 embeddings (resumable, auto-deletes raw slides)
python scripts/05_extract_wsi_features.py --encoder phikon_v2 --out-dir data/features/tcga_crc_phikon_v2 --prefetch 2 --batch-size 256 --max-patches 2000
python scripts/05b_extract_cptac_wsi_features.py --encoder phikon_v2 --out-dir data/features/cptac_crc_phikon_v2 --batch-size 256 --max-patches 2000

# 3. Run Stages 2, 3, and 4 end-to-end (~4 min on GPU)
python scripts/11_run_stages2_3_4_gpu.py \
  --tcga-feats data/features/tcga_crc_phikon_v2 \
  --cptac-feats data/features/cptac_crc_phikon_v2 \
  --out-dir results/v6_real_results \
  --epochs 60 --patience 12 --max-patches 2000 --r-gate 0.30

# 4. Regenerate all publication vector figures (SVG, PDF, 2x PNG)
python scripts/00_plot_method_figure.py
python scripts/10_plot_real_stage1_figures.py
python scripts/12_plot_real_stages2_3_4_figures.py
```