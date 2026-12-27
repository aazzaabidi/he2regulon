# CoRegNet-COAD (CCLE) — Pure Drop-In Bundle for `he2regulon`

This bundle provides a **100% pure CCLE `CoRegNet-COAD`** regulatory network and sample-independent **Welch TF influence** Python SDK designed to **completely replace `CollecTRI`, `DoRothEA`, and `decoupleR`** in the revised `he2regulon` manuscript.

---

## 1. Strict Purity & Zero-Leakage Guarantee

- **Zero `CollecTRI`, zero `DoRothEA`, zero `ExTRI`, zero `decoupleR`, zero `OmniPath` literature priors.** Every regulatory edge comes strictly from the refined CCLE colorectal cancer `CoRegNet` object (`coad_refinedGRN.rda`, class `coregnet`).
- **Zero patient overlap with TCGA-COAD/READ or CPTAC-2:** `CoRegNet-COAD` was inferred exclusively from **74 DepMap/CCLE colorectal cancer cell lines (`ACH-...`, `19,221 genes × 74 lines`)** using `hLICORN_fast` (`maxCoreg = 3`) and refined with ChIP/TFBS (`10.71×` enrichment, `p = 0`, `6,861` evidences) and PPI (`9.95×` enrichment, `p = 0`, `1,255` evidences).
- **Zero bulk TME confounding:** Because inference uses pure malignant epithelial cell lines rather than bulk tumors, regulons directly capture cell-intrinsic CRC programs (`HNF4A`, `HNF1A`, `CDX1`, `CDX2`, `FOXA2`, `SMAD4`, `MYB`, `NR1I2`, `VDR`, `PPARA`, `GATA6`) with a **near-balanced 52.1% activating / 47.9% repressing** split (vs. `85.9% / 14.1%` in `CollecTRI`).
- **Metadata note:** `is_lambert_tf` and `tf_dbd` columns are annotation-only metadata from Lambert et al. (*Cell* 2018); zero edges were added or modified.

---

## 2. File Inventory

| File | Description | Key Contents |
|---|---|---|
| `CoRegNet_COAD_CCLE_edges.tsv.gz` | All directed `CoRegNet-COAD` edges (`grn@adjacencyList$bytf`) | **25,496 edges**, **668 TFs**, **6,374 target genes** (`52.1% +1 / 47.9% -1`), `r2`, `merge_score`, `has_tfbs`, `cooperators_in_rule`, `is_lambert_tf`, `tf_dbd` |
| `CoRegNet_COAD_CCLE_regulons_summary.tsv` | Per-TF target balance and eligibility table | **668 rows**: `165` TFs with `|A_k|>=10 & |R_k|>=10` (`156` strictly `>10`, `238` with `>=5` each) |
| `CoRegNet_COAD_CCLE_coregulators.tsv.gz` | Cooperative TF–TF pairs (`grn@coRegulators`) | **2,840 pairs** (`n_shared_targets`, `n_shared_act`, `n_shared_rep`, `support`, `fisher_p`, `adj_p`, `has_ppi`) |
| `CoRegNet_COAD_CCLE_provenance.json` | Machine-readable provenance & inference parameters | Full parameters, TFBS/PPI enrichments, exact counts, zero-overlap assertions, references |
| `coregnet_influence_he2regulon.py` | Complete Python SDK (`numpy`/`pandas` + stdlib `--self-test`) | Loaders, pool freezing, fold-anchored baseline, exact Welch TF influence, cooperative pair scoring, matched random nulls |

---

## 3. Mathematical Formulation (Replacing `decoupleR` `rank-ULM`)

For each patient $i$ independently (strict `N = 1` sample invariance across genes $g \in \mathcal{G}_{\text{expr}}$):

1. **Intra-patient standardization across genes:**
   - *Mode `"zscore"` (exact parity with R `cRegMap:::computeInf()`)*: $\tilde{x}_{i,g} = (x_{i,g} - \bar{x}_i) / s_i$, with sample SD ($ddof=1$).
   - *Mode `"rank"` (monotone-invariant `rank-Welch`)*: apply the same standardization to intra-patient average (mid-)ranks.
   - *Optional fold-anchored gene baseline (strictly fit on $\mathcal{D}^{(-f)}_{\text{train}}$)*: subtract $\mu^{\text{train}}_g = \frac{1}{|\mathcal{D}^{(-f)}_{\text{train}}|} \sum_{j \in \mathcal{D}^{(-f)}_{\text{train}}} \tilde{x}_{j,g}$ to remove intrinsic gene-abundance bias without using any held-out or test batch statistics.

2. **CoRegNet Welch two-sample $t$-test TF influence:** contrasting activating targets $A_k$ (`mor = +1`) vs. repressing targets $R_k$ (`mor = -1`), requiring $|A_k| \ge 10$ and $|R_k| \ge 10$:
   $$I_{i,k} = \frac{\bar{\tilde{x}}_{i, A_k} - \bar{\tilde{x}}_{i, R_k}}{\sqrt{\frac{s^2_{i, A_k}}{|A_k|} + \frac{s^2_{i, R_k}}{|R_k|}}}$$

3. **Optional cooperative TF–TF influence (`add_coregulators=True`):** scores each cooperative pair $(k_1, k_2)$ from `CoRegNet_COAD_CCLE_coregulators.tsv.gz` on its shared activating ($A_{k_1} \cap A_{k_2}$) vs. shared repressing ($R_{k_1} \cap R_{k_2}$) targets.

This Python implementation is verified numerically against R `cRegMap:::computeInf()` to `< 1e-6` max absolute error (both with and without baseline subtraction) and exact `0.0` `N = 1` sample-independence difference.

---

## 4. Quick Start (Python 3.13)

```bash
# Stdlib-only verification of all bundle files & invariants
python3 coregnet_influence_he2regulon.py --self-test
```

```python
from coregnet_influence_he2regulon import (
    load_coregnet_edges,
    load_coregnet_coregulators,
    freeze_coregnet_pool,
    fit_sample_independent_baseline,
    compute_coregnet_influence,
    generate_matched_random_coregnet,
)

# 1. Load pure CCLE CoRegNet-COAD network & cooperative pairs
edges = load_coregnet_edges("CoRegNet_COAD_CCLE_edges.tsv.gz")
coreg = load_coregnet_coregulators("CoRegNet_COAD_CCLE_coregulators.tsv.gz", max_padj=0.05)

# 2. Freeze balanced K_max=100 pool strictly from prior graph (|A_k|>=10, |R_k|>=10, Jaccard<=0.70)
pool_edges, selected_tfs = freeze_coregnet_pool(
    edges, k_max=100, min_act=10, min_rep=10, max_jaccard=0.70
)

# 3. Fit training-fold gene baseline ONLY on D_train^(-f) (no test/external data!)
#    expr_train, expr_val, expr_cptac: DataFrames (patients x genes, log2(TPM+1))
baseline = fit_sample_independent_baseline(expr_train, norm_mode="zscore")

# 4. Compute sample-independent CoRegNet Welch TF influence
R_train = compute_coregnet_influence(expr_train, pool_edges, baseline=baseline, norm_mode="zscore")
R_val   = compute_coregnet_influence(expr_val,   pool_edges, baseline=baseline, norm_mode="zscore")
R_cptac = compute_coregnet_influence(expr_cptac, pool_edges, baseline=baseline, norm_mode="zscore")

# Optional monotone-invariant rank-Welch variant (no CPTAC-2 selection needed):
# R_rank_train = compute_coregnet_influence(expr_train, pool_edges, baseline=None, norm_mode="rank")

# 5. Stage 1 / Stage 2 matched random CoRegNet control (exact |A_k| and |R_k| per TF)
rand_edges = generate_matched_random_coregnet(pool_edges, gene_universe=expr_train.columns, seed=42)
R_rand_train = compute_coregnet_influence(expr_train, rand_edges, baseline=baseline, norm_mode="zscore")
```

---

## 5. Primary References

1. Nicolle R, Radvanyi F, Elati M. *CoRegNet: reconstruction and integrated analysis of co-regulatory networks.* **Bioinformatics** 2015; 31(18):3066–3068.
2. Bernhard C, Geles K, Pawlak G, et al. *A coregulatory influence map of glioblastoma heterogeneity and plasticity.* **npj Precision Oncology** 2025; 9:110.
3. Moreno-Vega A, Zambrano M, Estrada-Virrueta L, et al. *FGFR3-driven gene regulatory network analysis reveals a protumoral role for p63 in luminal bladder tumors.* **J Clin Invest** 2026; 136:e193280.
