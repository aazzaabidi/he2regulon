# Regulon-Governed Explainability & Post-Hoc Auditing in Computational Pathology (`he2regulon`)

End-to-end codebase for **Regulon-Governed Explainability and Counterfactual Shortcut Auditing in Computational Pathology** (*Machine Learning with Applications*, colorectal carcinoma: `TCGA-COAD/READ` discovery $\rightarrow$ `CPTAC-2` strict zero-shot external H\&E-only testing + `HEST-1k` / Visium HD spatial validation).

## Repository Structure

```text
he2regulon/
├── data/
│   ├── manifests/          # Verified TCGA-COAD/READ (609 pts) & CPTAC-2 (106 pts) manifests, MSI & confounder labels
│   ├── prior/              # Frozen CollecTRI, DoRothEA A-C, and MSigDB Hallmarks gene sets
│   └── splits/             # Site-disjoint, MSI-balanced 5-fold CV splits (37 hospitals, zero TSS overlap)
├── src/he2regulon/
│   ├── stage2_disentanglement.py   # Linear (Ridge) + Nonlinear (GBDT) Delta R^2, within-class r, matched pairs
│   ├── stage3_audit.py             # Global rho_audit + label-conditioned rho_cond + counterfactuals + discordance
│   └── stage4_model.py             # Cross-fitted linear TF-only CBM, residual extension, measured-RNA substitution
├── scripts/
│   ├── 01_fetch_paired_manifests.py        # [DONE] GDC paired TCGA-CRC manifest
│   ├── 03_download_rna_and_score_regulons.py  # Downloads TCGA-CRC bulk RNA-seq (608/609) -> data/processed/
│   ├── 04_fetch_cptac_external.py             # Downloads CPTAC-2 bulk RNA-seq (106/106) -> data/processed/
│   ├── 05_extract_wsi_features.py          # [GPU] Streams TCGA .svs -> UNI .h5 (auto-deletes raw .svs)
│   ├── 05b_extract_cptac_wsi_features.py   # [GPU] Streams CPTAC IDC DICOM WSIs -> UNI .h5 + FFPE/frozen audit
│   ├── 08_fetch_priors_and_confounders.py  # [DONE] Priors, anatomical confounders & balanced splits
│   ├── 09_stage1_fair_baselines_benchmark.py # [DONE] Fair 8-baseline + 50-seed rank-ULM Stage 1 benchmark
│   ├── 10_plot_real_stage1_figures.py      # [DONE] Real Python-computed Figure 2 & Figure S1
│   └── 11_run_stages2_3_4_gpu.py           # [GPU] End-to-end Stages 2, 3, and 4 training & evaluation
├── results/
│   ├── stage1_fair_benchmark/              # [DONE] Verified Stage 1 JSON/CSV outputs
│   └── figures/                            # [DONE] Vector PDF/PNG Stage 1 & Architecture figures
└── paper/                                  # Synchronized Overleaf LaTeX sections & references.bib
```

---

## Status

- **Stage 1 (RNA Compression & Fair 8-Baseline Oracle Benchmark): COMPLETED.**
  All manifests, site-disjoint MSI-balanced splits (`data/splits/tcga_crc_tss_msi_balanced_5fold.csv`), priors, Stage 1 results (`results/stage1_fair_benchmark/`), and real Python figures (`results/figures/`) are already committed.
- **Stages 2, 3, and 4 (Visual H\&E $\rightarrow$ Regulons, Composition Disentanglement, Counterfactual Audit & Ante-Hoc CBM): READY TO RUN ON GPU.**

---

## Instructions for GPU Execution (Stages 2, 3 & 4)

### 1. Setup 64-bit Python GPU Environment
```bash
git clone <YOUR_REPO_URL>
cd he2regulon
python -m venv .venv && source .venv/bin/activate   # or conda create -n he2reg python=3.11
pip install -r requirements_gpu.txt
```
> **Note for Linux OpenSlide:** install system library first (`sudo apt-get install -y openslide-tools libopenslide-dev`).
> **Note for `UNI` (MahmoodLab/UNI):** request access on Hugging Face and run `huggingface-cli login` (or pass `--encoder ctranspath_fallback` for a quick open-weights smoke test without HF auth).

### 2. Reconstruct Cached Bulk RNA Matrices (~3 minutes)
Because raw STAR-Counts RNA files are excluded from Git, regenerate `data/processed/tcga_crc_expr_log2tpm.npz` and `data/processed/cptac_crc_expr_log2tpm.npz`:
```bash
python scripts/03_download_rna_and_score_regulons.py
python scripts/04_fetch_cptac_external.py
```

### 3. Stream WSI Patch Embeddings on GPU (Never Stores 328 GB Raw WSIs)
Each slide is downloaded to `/tmp`, tiled at $20\times$ ($256 \times 256$ px), encoded with frozen UNI into a compact `~3-8 MB` `.h5` file, and deleted immediately. Both scripts are **resumable** (safe to stop and restart).
```bash
# Quick 20-slide pilot test first (recommended):
python scripts/05_extract_wsi_features.py --encoder uni --max-slides 20

# Full TCGA-COAD/READ (609 paired slides) -> data/features/tcga_crc_uni/
python scripts/05_extract_wsi_features.py --encoder uni

# Full CPTAC-2 CRC (106 slides + automatic FFPE vs. Fresh-Frozen preservation CSV) -> data/features/cptac_crc_uni/
python scripts/05b_extract_cptac_wsi_features.py --encoder uni
```

### 4. Run Stages 2, 3, and 4 End-to-End on GPU
```bash
python scripts/11_run_stages2_3_4_gpu.py \
  --tcga-feats data/features/tcga_crc_uni \
  --cptac-feats data/features/cptac_crc_uni \
  --out-dir results/stages2_3_4
```

### 5. Share Results Back via GitHub
Once finished, commit and push the lightweight result summaries (the `.gitignore` automatically keeps raw slides/features out of Git):
```bash
git add data/manifests/cptac_crc_wsi_preservation.csv results/stages2_3_4/*.json results/stages2_3_4/*.csv
git commit -m "Add GPU results for Stages 2, 3, and 4"
git push
```
*(If sharing `results/stages2_3_4/oof_and_cptac_predictions.npz` for plotting Figures 3–5, send that single small `.npz` file alongside or force-add it if < 25 MB.)*
