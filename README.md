# From Histology to Transcription Factor Regulons (`he2regulon`)

Reproducible codebase, unified full-cohort peer-review-hardened results (`v6` + `unified_stage3_4_reference.json`), vector figures, and Elsevier `cas-sc` LaTeX manuscript for **From Histology to Transcription Factor Regulons: Privileged-Information Concept Bottlenecks and Composition-Adjusted Validation in Computational Pathology** (targeting *Machine Learning with Applications*, Elsevier).

Evaluated across multi-institutional colorectal carcinoma: **`TCGA-COAD/READ`** discovery ($N = 609$ paired patients, $37$ hospitals, $5$-fold site-disjoint MSI-balanced CV) $\rightarrow$ **`CPTAC-2`** strict zero-shot H&E-only external testing ($N = 106$ patients, $24$ MSI-H), using frozen **Phikon-v2** pathology foundation embeddings ($d = 1024$). All Stage 4 and Appendix A (Stage 3) results originate from a single frozen deterministic float32 patch-embedding reference cache (`results/v6_real_results/unified_stage3_4_reference.json`).

---

## Summary of Unified Full-Cohort Results (`v6`, Phikon-v2)

| Stage | Task / Evaluation | TCGA-COAD/READ (5-Fold Site-Disjoint) | CPTAC-2 (Strict Zero-Shot Visual) |
| :--- | :--- | :--- | :--- |
| **Stage 1** | Cross-cohort RNA shift (`rank-ULM` vs. $z$-score) | $\|\Delta\mu\|: 0.858 \to \mathbf{0.437}$, $\sigma$-ratio: $0.648 \to \mathbf{0.915}$ | — |
| **Stage 1** | RNA-Oracle MSI-H AUROC (`100` CollecTRI TFs) | `0.905` `[0.849, 0.966]` | `0.992` `[0.980, 1.000]` |
| **Stage 2** | Visual regulon prediction (`100` TFs, H&E-only) | Median $r = \mathbf{0.439}$, $r_{\text{partial}} = \mathbf{0.304}$ (`100/100 > 0`) | Median $r_{\text{ext}} = \mathbf{0.356}$ (`82/100` CI $> 0$) |
| **Stage 2** | Beyond composition + site (BH-FDR $q<0.05$, clipped $\Delta R^2_+$) | **`46/100`** both (`31` Ridge-only, `4` GBDT-only, `19` neither; Random ctrl: `57/100`, $r=0.320$) | **`38`** overlap Ridge+GBDT & CI $> 0$ (Random $r_{\text{ext}}=0.240$, `62/100`) |
| **Stage 4** | **CollecTRI TF-Only CBM (`C=0.25`)** (**MSI-H**) | **`0.785`** `[0.737, 0.824]` (mean-fold `0.782 ± 0.082`; AUPRC `0.473`) | **`0.936`** `[0.879, 0.983]` (indiv `0.910 ± 0.018`; AUPRC `0.859`) |
| **Stage 4** | **Black-Box ABMIL (3 seeds, raw / site-$z$)** (**MSI-H**) | Raw `0.674` `[0.602, 0.756]` (`+0.111` vs TF) \| Site-$z$ **`0.754`** `[0.712, 0.800]` | **`0.933`** `[0.850, 0.989]` (indiv `0.909 ± 0.009`; AUPRC `0.883`) |
| **Stage 4** | **RNA-Isolation & Representation Controls** (**MSI-H**) | RNA-PCA **`0.813`** \| Random `0.787` \| Nested Probe `0.775` \| Fixed Probe `0.742` \| Image-PCA `0.701` \| Permuted RNA `0.552 ± 0.020` | RNA-PCA `0.928` \| Random `0.929` \| Nested Probe **`0.858`** ($\Delta=+0.079$ `[+0.015, +0.152]`) \| Fixed `0.867` \| Image-PCA `0.922` \| Permuted `0.703 ± 0.038` |
| **Stage 4** | **Pathologic Stage III/IV Contrast** (near-chance) | TF-Only `0.582` \| ABMIL `0.558` \| Nested Probe `0.564` \| Image-PCA `0.577` | TF-Only `0.617` \| ABMIL `0.589` \| Nested Probe `0.559` \| Image-PCA `0.621` |
| **Stage 4** | **Governance & Measured-RNA Fidelity** (**MSI-H**) | Combined TF share **`96.2%`**; RNA-Sub **`0.782 -> 0.819`**; weighted $r = 0.454$, unweighted $r = \mathbf{0.341}$, top-5 sign **`80.0%`** | — |
| **App. A** | **Exploratory Stage 3 Shortcut Screening** (3-seed ABMIL) | Clean ABMIL `PASS` (`0.786 / 0.763`) vs. Within-Class Artifact `FAIL` (`-0.029 / -0.243`; $\rho=0.778$ fooled), Site-Shift `FAIL`, Noise `FAIL`; Stain Hybrid boundary documented; RNA-PCA audit space fails clean models | — |
| **App. A** | **Calibrated Error Dissection** (train-prev threshold) | ABMIL: `132/575` (`23.0%`) → `85` visual (`64.4%`) vs. `47` discordant (`35.6%`); TF-Only: `109/575` (`19.0%`) → `64` (`58.7%`) vs. `45` (`41.3%`) | — |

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
│   ├── 00_plot_method_figure.py               # Vector Figure 1 (pipeline architecture diagram)
│   ├── 03_download_rna_and_score_regulons.py  # Batch GDC TCGA-CRC bulk RNA-seq download -> .npz
│   ├── 04_fetch_cptac_external.py             # Batch GDC CPTAC-2 bulk RNA-seq download -> .npz
│   ├── 05_extract_wsi_features.py             # [GPU] Parallel-prefetch TCGA .svs -> Phikon-v2 .h5
│   ├── 05b_extract_cptac_wsi_features.py      # [GPU] Parallel-prefetch CPTAC IDC DICOM -> Phikon-v2 .h5
│   ├── 09_stage1_fair_baselines_benchmark.py  # Fair 8-baseline + 50-seed rank-ULM Stage 1 benchmark
│   ├── 10_plot_real_stage1_figures.py         # Real Python-computed Figure 2 & Figure S1
│   ├── 11_run_stages2_3_4_gpu.py              # [GPU] Stage 2 full disentanglement & initial Stages 3-4 pipeline
│   ├── 12_plot_real_stages2_3_4_figures.py    # Real Python-computed Figures 3, 4, and 5 (from unified JSON)
│   ├── 13_mlwa_sensitivity_and_interventions.py # CPU sensitivity & Stage 2 multicollinearity audit
│   ├── 15_mlwa_reviewer2_controls.py          # Stage 2 matched random-regulon disentanglement control
│   └── 16_unified_reference_run.py            # [GPU] SINGLE unified deterministic float32 Stage 3 & Stage 4 reference run
├── notebooks/
│   └── he2regulon_kaggle_gpu.ipynb            # Clean Kaggle T4 x2 production notebook (auto-reuses saved .h5)
├── results/
│   ├── stage1_fair_benchmark/                 # Verified Stage 1 JSON/CSV outputs
│   ├── v6_real_results/                       # Verified Stage 2 CSVs + unified_stage3_4_reference.json
│   └── figures/                               # Publication vector PDF, SVG, and 2x PNG figures (Figs 1-5 & S1)
└── paper/                                     # Complete Elsevier cas-sc LaTeX manuscript (0-abstract..8-appendix) & references.bib
```

---

## Reproducing End-to-End on Kaggle (Recommended)

1. Open [notebooks/he2regulon_kaggle_gpu.ipynb](notebooks/he2regulon_kaggle_gpu.ipynb) on Kaggle with **Accelerator: `GPU T4 x2`** and **Internet: `ON`**.
2. *(Optional fast mode)* If you already extracted `.h5` embeddings in a previous Kaggle notebook version, attach that notebook via **+ Add Input → Your Work** — the notebook automatically detects cached `.h5` and `.npz` files in `/kaggle/input`.
3. Run `scripts/11_run_stages2_3_4_gpu.py` (Stage 2) and `scripts/16_unified_reference_run.py` (single frozen float32 unified reference for Stage 4 + Appendix A Stage 3).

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

# 3. Run Stage 2 disentanglement + unified deterministic Stage 3 & Stage 4 reference run
python scripts/11_run_stages2_3_4_gpu.py \
  --tcga-feats data/features/tcga_crc_phikon_v2 \
  --cptac-feats data/features/cptac_crc_phikon_v2 \
  --out-dir results/v6_real_results \
  --epochs 60 --patience 12 --max-patches 2000 --r-gate 0.30

python scripts/16_unified_reference_run.py \
  --tcga-feats data/features/tcga_crc_phikon_v2 \
  --cptac-feats data/features/cptac_crc_phikon_v2 \
  --out-dir results/v6_real_results \
  --seeds 42 43 44 --max-patches 2000

# 4. Regenerate all publication vector figures (SVG, PDF, 2x PNG)
python scripts/00_plot_method_figure.py
python scripts/10_plot_real_stage1_figures.py
python scripts/12_plot_real_stages2_3_4_figures.py
```
