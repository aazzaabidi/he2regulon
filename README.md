# Privileged CoRegNet Transcriptomic Supervision for H&E Whole-Slide Classification (`he2regulon`)

Reproducible codebase, unified single-run v7 full-cohort results (`results/coregnet_ccle_v7_results/coregnet_ccle_v7_master.json`), vector figures, and Elsevier `cas-sc` LaTeX manuscript for **Privileged CoRegNet Transcriptomic Supervision for H&E Whole-Slide Classification: Composition-Adjusted Predictability, Multi-Endpoint Evaluation, and Inter-Hospital Stability** (targeting *Machine Learning with Applications*, Elsevier).

Built 100% on a malignant-epithelial colorectal cooperative gene regulatory network (**CoRegNet-COAD**, inferred exclusively on $74$ DepMap/CCLE CRC cell lines with zero TCGA/CPTAC-2 overlap; $25{,}496$ balanced signed edges [$52.1\%$ $+1$ / $47.9\%$ $-1$], $2{,}840$ cooperative TF--TF pairs) and CoRegNet's native sample-independent **Welch TF influence** estimator (`N = 1` invariant, strict train-only baseline, zero upstream CPTAC-2 consultation). Evaluated across multi-institutional **`TCGA-COAD/READ`** ($N = 609$ paired patients, $37$ hospitals, $5$-fold site-disjoint CV) $\rightarrow$ strict zero-shot **`CPTAC-2`** ($N = 106$ patients) across **six DNA and pathologic endpoints** (`MSI-H`, `BRAF_mut`, `TP53_mut`, `APC_mut`, `KRAS_mut`, and `Stage III/IV`) using frozen **Phikon-v2** embeddings.

---

## Summary of Unified Full-Cohort v7 Results (Pure CCLE `CoRegNet-COAD`, Phikon-v2)

| Stage | Task / Evaluation | TCGA-COAD/READ (5-Fold Site-Disjoint) | CPTAC-2 (Zero-Shot H&E-Only) |
| :--- | :--- | :--- | :--- |
| **Stage 1** | Cross-cohort geometry (4,950 TF pairs) | Inter-TF matrix $r = \mathbf{0.968}$ (within-TCGA $z$-vs-rank $r = \mathbf{0.991}$) | — |
| **Stage 1** | RNA-Oracle across all 6 endpoints (vs. 50-seed random) | Beats 50-seed random on **6/6** endpoints (`MSI` `0.902` vs `0.878`; `BRAF` `0.912` vs `0.880`; `TP53` `0.831` vs `0.806`; `APC` `0.748` vs `0.698`; `KRAS` `0.753` vs `0.752`; `Stage` `0.687` vs `0.643`) | `MSI` `0.995` \| `BRAF` `0.902` \| `TP53` `0.724` \| `KRAS` `0.880` (vs `0.824`) \| `APC` `0.687` \| `Stage` `0.615` (`0.658` co-reg) |
| **Stage 2** | Strictly nested composition-adjusted predictability (`1,000` site-block resamples) | **`56/100`** pass **BOTH** Ridge & GBDT ($q<0.05$; $r = \mathbf{0.461}$, $r_{\text{partial}} = \mathbf{0.368}$); CoReg pairs **`32/73`** BOTH | Median $r_{\text{ext}} = \mathbf{0.518}$ (**`97/100`** CI $>0$, **`55/56`** overlap); CoReg pairs $r_{\text{ext}} = \mathbf{0.483}$ (`67/73`) |
| **Stage 2** | Matched random controls (std & $R^2_{\text{null}}$-matched) | Std Random: `41/100` BOTH ($r = 0.281$); $R^2_{\text{null}}$-Matched Random: `43/100` BOTH ($r = 0.350$) | Std Random $r_{\text{ext}} = 0.263$; $R^2_{\text{null}}$-Matched Random $r_{\text{ext}} = 0.329$ |
| **Stage 3** | **MSI-H** (`95/575` TCGA; `24/105` CPTAC-2) | CoRegNet **`0.799`** (Nested **`0.806`**, Lambert **`0.814`**) \| RNA-PCA `0.810` \| Random `0.784` \| Nested Probe `0.785` \| **ImgPCA 7D `0.440`** \| **PermRNA `0.585`** \| ABMIL AUROC `0.681` (site-$z$ `0.752`) \| ABMIL LogLoss `0.711` \| MLP `0.619` | CoRegNet **`0.928`** \| RNA-PCA `0.921` \| Random `0.929` \| Nested Probe `0.885` \| **ImgPCA 7D `0.563`** \| **PermRNA `0.832`** \| ABMIL `0.929` / `0.933` \| MLP `0.910` |
| **Stage 3** | **Non-Saturated WES DNA Mutations** (`TP53`, `BRAF`, `APC`, `KRAS`) | `TP53`: CoRegNet **`0.734`** vs Probe `0.651` ($\Delta=+0.067$), ABMIL `0.673`, Random `0.654`; `BRAF`: CoRegNet **`0.769`** (`20`-Mod **`0.771`**) vs Probe `0.612`, ABMIL `0.632` | `TP53`: CoRegNet **`0.694`** vs Probe `0.630`, ABMIL `0.646`; `BRAF`: CoRegNet **`0.815`** vs Probe `0.667`, ABMIL `0.745` |
| **Stage 3** | **Complete 24-Model Logit Drift** (`n=575`, `36` TSS) | Pure within-fold hospital drift: **RNA CBMs `0.051–0.098`** vs. Probes `0.133–0.156`, ABMIL LogLoss `0.149` (total `0.284`), ABMIL AUROC `0.252` (total `0.419`), MLP `0.340` (`0.475`), ImgPCA 7D (`0.402`), PermRNA (`0.410`) | — |
| **Stage 3** | **Driver Fidelity & Residual Share** | Shapley TF share **`88.1%`** (`5/5` folds); `10/10` top MSI drivers CI $> 0$ on CPTAC-2 RNA; unweighted RNA concordance $r = \mathbf{0.483}$; top-5 sign **`80.0%`** (`5/5` folds) | — |

---

## Reproducing the Unified v7 Pipeline

```bash
git clone https://github.com/aazzaabidi/he2regulon.git
cd he2regulon
pip install -r requirements_gpu.txt

# 1. Verify pure CCLE CoRegNet-COAD bundle & Welch TF influence invariants
python src/he2regulon/coregnet_influence.py --self-test

# 2. Fetch non-saturated WES DNA mutation endpoints (TCGA + CPTAC-2)
python scripts/04c_fetch_molecular_endpoints.py

# 3. Run unified single-run v7 Stages 1-3 pipeline on GPU (using cached Phikon-v2 .h5 bags)
python -u scripts/17_run_coregnet_ccle_full_pipeline.py \
  --tcga-feats data/features/tcga_crc_phikon_v2 \
  --cptac-feats data/features/cptac_crc_phikon_v2 \
  --out-dir results/coregnet_ccle_v7_results \
  --stage2-perms 1000 --stage1-rand-seeds 50 --seeds 42 43 44

# 4. Regenerate all 6 publication vector figures (SVG, native PDF, 2x PNG)
python scripts/18_plot_coregnet_v7_figures.py
```
