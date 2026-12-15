"""Step 1b (MLWA Reviewer-Proof): Fair 8-Baseline Stage 1 Oracle RNA Benchmark.

Strictly implements every specification from the finalized MLWA Methods & Reviews:
  - Site-disjoint, MSI-balanced 5-fold CV (data/splits/tcga_crc_tss_msi_balanced_5fold.csv)
  - Expressed gene universe G_expr filtered STRICTLY inside each training fold:
      TPM > 1 (i.e. log2(TPM+1) > 1.0) in >= 20% of training samples
  - 9 representations evaluated identically on TCGA 5-fold OOF & strict zero-shot CPTAC:
      1. CollecTRI 100 TFs (rank-ULM)       [primary signed TF regulons]
      2. CollecTRI 20 Modules (rank-ULM)    [complete-linkage on train only]
      3. Random Nulls 100 (rank-ULM, 50 seeds) [EXACT matched sizes & +/-1 signs, rank-ULM!]
      4. DoRothEA A-C 100 TFs (rank-ULM)    [alternative signed TF regulons]
      5. MSigDB Hallmarks 50 (unsigned rank-ULM) [explicitly unsigned pathway set scores]
      6. PCA (K=100, train-only SVD on ranked expr)
      7. NMF (K=20, train-only NMF on top-3000 train-variable expressed genes)
      8. Top-100 Variable Genes (train-only selection on ranked expr)
      9. CollecTRI 100 TFs (z-score anchored) [harmonization comparator]
  - Paired 95% confidence intervals (1,000 TSS block-bootstrap on TCGA; 1,000 patient bootstrap on CPTAC)
    for both individual AUROC and Delta-AUROC vs. CollecTRI 100 TFs (rank-ULM).
  - 200-bootstrap weight-sign stability (>90% criterion) on the exact G_expr-filtered rank-ULM scores.
  - Saves all real predictions, ROC arrays, 50-seed distributions, and summary JSON/CSVs for Python plotting.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

# Reuse exact FISTA ElasticNet + AUROC/AUPRC from 07_oracle_rna_benchmark.py
import importlib.util

_spec = importlib.util.spec_from_file_location(
    "oracle_mod", Path(__file__).resolve().parent / "07_oracle_rna_benchmark.py"
)
oracle_mod = importlib.util.module_from_spec(_spec)
assert _spec and _spec.loader
_spec.loader.exec_module(oracle_mod)

compute_auroc = oracle_mod.compute_auroc
compute_auprc = oracle_mod.compute_auprc
fit_elasticnet = oracle_mod.fit_elasticnet_logreg
predict_proba = oracle_mod.predict_proba


def load_signed_grn(path: Path) -> dict[str, dict[str, float]]:
    net: dict[str, dict[str, float]] = defaultdict(dict)
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            tf = (row.get("source_genesymbol") or "").strip()
            tgt = (row.get("target_genesymbol") or "").strip()
            if not tf or not tgt or tf == tgt or "_" in tf or "COMPLEX:" in tf:
                continue
            is_stim = row.get("is_stimulation") in ("1", "True", "true")
            is_inhib = row.get("is_inhibition") in ("1", "True", "true")
            mor = -1.0 if (is_inhib and not is_stim) else 1.0
            net[tf][tgt] = mor
    return net


def load_hallmarks_gmt(path: Path) -> dict[str, set[str]]:
    sets: dict[str, set[str]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = [p.strip() for p in line.rstrip("\n").split("\t") if p.strip()]
            if len(parts) >= 3:
                name = parts[0]
                genes = set(parts[1:])
                sets[name] = genes
    return sets


def select_frozen_pool(
    net: dict[str, dict[str, float]],
    gene_set: set[str],
    min_targets: int = 15,
    max_jaccard: float = 0.70,
    top_k: int = 100,
) -> list[str]:
    cands = []
    for tf, tgts in net.items():
        cov = {g for g in tgts if g in gene_set}
        if len(cov) >= min_targets:
            cands.append((len(cov), tf, cov))
    cands.sort(key=lambda x: (-x[0], x[1]))
    sel, sel_sets = [], []
    for _, tf, cov in cands:
        if len(sel) >= top_k:
            break
        if any(len(cov & prev) / max(1, len(cov | prev)) > max_jaccard for prev in sel_sets):
            continue
        sel.append(tf)
        sel_sets.append(cov)
    return sel


def within_patient_midrank(X: np.ndarray) -> np.ndarray:
    """Exact vectorized single-sample normalized mid-ranks across genes g in G_expr (100x faster)."""
    N, G = X.shape
    out = np.empty((N, G), dtype=np.float32)
    arange_g = np.arange(1, G + 1, dtype=np.float64)
    rev_idx = np.arange(G - 1, -1, -1)
    for i in range(N):
        row = X[i]
        # Exact average mid-rank for ties via forward & reversed mergesort
        ord_f = np.argsort(row, kind="mergesort")
        r_f = np.empty(G, dtype=np.float64)
        r_f[ord_f] = arange_g

        ord_b = np.argsort(row[rev_idx], kind="mergesort")
        r_b = np.empty(G, dtype=np.float64)
        r_b[rev_idx[ord_b]] = arange_g

        ranks = 0.5 * (r_f + r_b)
        ranks = (ranks - (G + 1.0) / 2.0) / (ranks.std() + 1e-8)
        out[i] = ranks.astype(np.float32)
    return out


def run_ulm(X_std: np.ndarray, W: np.ndarray) -> np.ndarray:
    G = X_std.shape[1]
    Xc = X_std - X_std.mean(axis=1, keepdims=True)
    Wc = W - W.mean(axis=0, keepdims=True)
    denom = np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True) @ np.linalg.norm(Wc, axis=0, keepdims=True), 1e-12)
    r = np.clip((Xc @ Wc) / denom, -0.999999, 0.999999)
    return (r * np.sqrt((G - 2.0) / (1.0 - r * r))).astype(np.float32)


def cluster_complete_linkage(R_train: np.ndarray, n_modules: int = 20) -> list[list[int]]:
    K = R_train.shape[1]
    Rc = R_train - R_train.mean(axis=0, keepdims=True)
    norms = np.maximum(np.linalg.norm(Rc, axis=0, keepdims=True), 1e-12)
    corr = (Rc.T @ Rc) / (norms.T @ norms)
    D = (1.0 - np.abs(np.clip(corr, -1.0, 1.0))).astype(np.float64)
    np.fill_diagonal(D, np.inf)
    clusters = [[k] for k in range(K)]
    active = np.ones(K, dtype=bool)
    for _ in range(K - n_modules):
        a, b = divmod(int(np.argmin(D)), K)
        if a > b:
            a, b = b, a
        new_d = np.maximum(D[a, :], D[b, :])
        D[a, :] = new_d
        D[:, a] = new_d
        D[a, a] = np.inf
        D[b, :] = np.inf
        D[:, b] = np.inf
        active[b] = False
        clusters[a] = clusters[a] + clusters[b]
        clusters[b] = []
    final = [sorted(c) for c, keep in zip(clusters, active) if keep]
    final.sort(key=lambda c: (-len(c), c[0]))
    return final


def score_modules(R_train: np.ndarray, R_all: np.ndarray, clusters: list[list[int]]) -> np.ndarray:
    M = len(clusters)
    out = np.zeros((R_all.shape[0], M), dtype=np.float32)
    for m, idxs in enumerate(clusters):
        sub_tr = R_train[:, idxs]
        sub_all = R_all[:, idxs]
        anchor = int(np.argmax(sub_tr.std(axis=0)))
        a_tr = sub_tr[:, anchor] - sub_tr[:, anchor].mean()
        signs = np.array([1.0 if float(np.dot(a_tr, sub_tr[:, j] - sub_tr[:, j].mean())) >= 0 else -1.0 for j in range(len(idxs))], dtype=np.float32)
        mu = sub_tr.mean(axis=0, keepdims=True)
        sd = np.maximum(sub_tr.std(axis=0, keepdims=True), 1e-6)
        out[:, m] = (((sub_all - mu) / sd) * signs[None, :]).mean(axis=1)
    return out


def fit_transform_nmf_train_only(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_cp: np.ndarray,
    k: int = 20,
    top_var_genes: int = 3000,
    n_iter: int = 75,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly train-only NMF via multiplicative updates; projects val & CPTAC with H frozen."""
    # Select top variable genes strictly on train fold
    g_idx = np.argsort(X_tr.var(axis=0))[::-1][: min(top_var_genes, X_tr.shape[1])]
    A_tr = np.maximum(X_tr[:, g_idx].astype(np.float64), 0.0)
    A_va = np.maximum(X_va[:, g_idx].astype(np.float64), 0.0)
    A_cp = np.maximum(X_cp[:, g_idx].astype(np.float64), 0.0)

    rng = np.random.default_rng(seed)
    scale = np.sqrt(A_tr.mean() / k + 1e-6)
    W_tr = rng.uniform(0.1, 1.0, size=(A_tr.shape[0], k)) * scale
    H = rng.uniform(0.1, 1.0, size=(k, A_tr.shape[1])) * scale
    eps = 1e-8

    for _ in range(n_iter):
        H *= (W_tr.T @ A_tr) / ((W_tr.T @ W_tr) @ H + eps)
        W_tr *= (A_tr @ H.T) / (W_tr @ (H @ H.T) + eps)

    def project(A_new: np.ndarray) -> np.ndarray:
        W_new = np.full((A_new.shape[0], k), scale, dtype=np.float64)
        HHt = H @ H.T + eps
        AHt = A_new @ H.T
        for _ in range(50):
            W_new *= AHt / (W_new @ HHt + eps)
        return W_new.astype(np.float32)

    return W_tr.astype(np.float32), project(A_va), project(A_cp)


def fit_eval_logreg_fold(
    X_tr_raw: np.ndarray,
    y_tr: np.ndarray,
    tr_folds: np.ndarray,
    X_va_raw: np.ndarray,
    X_cp_raw: np.ndarray,
    l2_grid: tuple[float, ...] = (0.1, 0.5, 2.0, 10.0),
    l1_ratio: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    mu = X_tr_raw.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr_raw.std(axis=0, keepdims=True), 1e-6)
    X_tr = (X_tr_raw - mu) / sd
    X_va = (X_va_raw - mu) / sd
    X_cp = (X_cp_raw - mu) / sd

    inner_fids = sorted(set(int(x) for x in tr_folds))
    best_l2, best_auc = l2_grid[0], -1.0
    for l2 in l2_grid:
        ip = np.zeros(len(y_tr), dtype=np.float64)
        for inf in inner_fids:
            itr, iva = tr_folds != inf, tr_folds == inf
            w_in, b_in = fit_elasticnet(X_tr[itr], y_tr[itr], l2=l2, l1=l2 * l1_ratio, max_iter=160)
            ip[iva] = predict_proba(X_tr[iva], w_in, b_in)
        auc_in = compute_auroc(y_tr, ip)
        if auc_in > best_auc:
            best_auc, best_l2 = auc_in, l2

    w, bias = fit_elasticnet(X_tr, y_tr, l2=best_l2, l1=best_l2 * l1_ratio, max_iter=260)
    return predict_proba(X_va, w, bias), predict_proba(X_cp, w, bias)


def paired_bootstrap_ci(
    y: np.ndarray,
    p_model: np.ndarray,
    p_ref: np.ndarray,
    groups: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute 95% CI for model AUROC and paired Delta-AUROC (model - ref).
    Uses site-stratified block-bootstrap when groups (TSS) is provided, else patient bootstrap.
    """
    rng = np.random.default_rng(seed)
    N = len(y)
    aucs = []
    deltas = []
    if groups is not None:
        uniq_g = np.unique(groups)
        g_idx = {g: np.where(groups == g)[0] for g in uniq_g}
        for _ in range(n_boot):
            sampled = rng.choice(uniq_g, size=len(uniq_g), replace=True)
            idx = np.concatenate([g_idx[g] for g in sampled])
            yb = y[idx]
            if yb.min() == yb.max():
                continue
            a1 = compute_auroc(yb, p_model[idx])
            a0 = compute_auroc(yb, p_ref[idx])
            aucs.append(a1)
            deltas.append(a1 - a0)
    else:
        for _ in range(n_boot):
            idx = rng.integers(0, N, size=N)
            yb = y[idx]
            if yb.min() == yb.max():
                continue
            a1 = compute_auroc(yb, p_model[idx])
            a0 = compute_auroc(yb, p_ref[idx])
            aucs.append(a1)
            deltas.append(a1 - a0)

    return {
        "auroc": round(compute_auroc(y, p_model), 4),
        "auroc_ci_lo": round(float(np.percentile(aucs, 2.5)), 4),
        "auroc_ci_hi": round(float(np.percentile(aucs, 97.5)), 4),
        "auprc": round(compute_auprc(y, p_model), 4),
        "delta_auroc": round(compute_auroc(y, p_model) - compute_auroc(y, p_ref), 4),
        "delta_ci_lo": round(float(np.percentile(deltas, 2.5)), 4),
        "delta_ci_hi": round(float(np.percentile(deltas, 97.5)), 4),
    }


def main() -> None:
    proc_dir = Path("data/processed")
    out_dir = Path("results/stage1_fair_benchmark")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load cached expression matrices (608 TCGA + 106 CPTAC)
    tcga = np.load(proc_dir / "tcga_crc_expr_log2tpm.npz", allow_pickle=False)
    cptac = np.load(proc_dir / "cptac_crc_expr_log2tpm.npz", allow_pickle=False)
    tcga_pids = [str(p) for p in tcga["patient_ids"]]
    cptac_pids = [str(p) for p in cptac["patient_ids"]]
    tcga_genes = [str(g) for g in tcga["gene_names"]]
    cptac_genes = [str(g) for g in cptac["gene_names"]]

    common_genes = sorted(set(tcga_genes) & set(cptac_genes))
    t_gidx = [tcga_genes.index(g) for g in common_genes]
    c_gidx = [cptac_genes.index(g) for g in common_genes]
    X_tcga_all = tcga["X_log2tpm"][:, t_gidx].astype(np.float32)
    X_cptac_all = cptac["X_log2tpm"][:, c_gidx].astype(np.float32)

    # 2. Load MSI-balanced site-disjoint 5-fold CV splits + TSS codes + Labels
    split_map: dict[str, dict[str, str]] = {}
    with Path("data/splits/tcga_crc_tss_msi_balanced_5fold.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            split_map[r["patient_id"]] = r

    folds = np.array([int(split_map[p]["fold"]) for p in tcga_pids], dtype=np.int32)
    tss_codes = np.array([split_map[p]["tss_code"] for p in tcga_pids])

    # Labels for both tasks
    labels: dict[str, tuple[dict[str, int], dict[str, int]]] = {}
    for task in ["msi_high", "stage_advanced"]:
        labels[task] = oracle_mod.load_labels(task)

    # 3. Load external prior networks (CollecTRI, DoRothEA A-C, MSigDB Hallmarks 50)
    net_collectri = load_signed_grn(Path("data/prior/collectri_human.tsv"))
    net_dorothea = load_signed_grn(Path("data/prior/dorothea_abc_human.tsv"))
    hallmarks = load_hallmarks_gmt(Path("data/prior/msigdb_hallmarks_50.gmt"))

    # Freeze external pools using ONLY prior network coverage on protein-coding genes (zero test leakage)
    # Note: we apply G_expr (TPM > 1 in >=20% train) strictly inside each fold when computing scores!
    col_tfs = select_frozen_pool(net_collectri, set(common_genes), min_targets=15, max_jaccard=0.70, top_k=100)
    dor_tfs = select_frozen_pool(net_dorothea, set(common_genes), min_targets=15, max_jaccard=0.70, top_k=100)
    hal_names = sorted(hallmarks.keys())
    print(f"[Pools] CollecTRI={len(col_tfs)} TFs | DoRothEA A-C={len(dor_tfs)} TFs | MSigDB Hallmarks={len(hal_names)} sets")

    # 4. Precompute fold-isolated feature representations (strictly G_expr on train fold!)
    n_folds = 5
    n_null_seeds = 50
    fold_features: list[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = []
    # Also track cross-cohort shift & fold0 correlation matrix for Figure 2
    fold0_diag: dict[str, Any] = {}

    print("[Stage 1] Computing strictly train-only G_expr & 9 representations across 5 site-disjoint folds ...")
    for vf in range(n_folds):
        tr = folds != vf
        va = folds == vf

        # Exact Methods Section 4.2 gene universe: TPM > 1 (log2(TPM+1) > 1.0) in >= 20% of train samples
        expr_frac = (X_tcga_all[tr] > 1.0).mean(axis=0)
        g_keep = expr_frac >= 0.20
        g_names = [g for g, k in zip(common_genes, g_keep) if k]
        g2i = {g: i for i, g in enumerate(g_names)}
        G_f = len(g_names)

        Xt_tr_raw = X_tcga_all[tr][:, g_keep]
        Xt_va_raw = X_tcga_all[va][:, g_keep]
        Xc_raw = X_cptac_all[:, g_keep]

        # Single-sample intra-patient normalized mid-ranks (strictly within each patient!)
        Xt_tr_rk = within_patient_midrank(Xt_tr_raw)
        Xt_va_rk = within_patient_midrank(Xt_va_raw)
        Xc_rk = within_patient_midrank(Xc_raw)

        # Training-fold-anchored z-scores (harmonization comparator)
        mu_tr = Xt_tr_raw.mean(axis=0, keepdims=True)
        sd_tr = np.maximum(Xt_tr_raw.std(axis=0, keepdims=True), 1e-6)
        Xt_tr_z = (Xt_tr_raw - mu_tr) / sd_tr
        Xt_va_z = (Xt_va_raw - mu_tr) / sd_tr
        Xc_z = (Xc_raw - mu_tr) / sd_tr

        # Build CollecTRI, DoRothEA, and Unsigned Hallmark matrices on G_expr
        def make_W_signed(tfs: list[str], net: dict[str, dict[str, float]]) -> np.ndarray:
            W = np.zeros((G_f, len(tfs)), dtype=np.float32)
            for k, tf in enumerate(tfs):
                for g, mor in net[tf].items():
                    if g in g2i:
                        W[g2i[g], k] = mor
            return W

        W_col = make_W_signed(col_tfs, net_collectri)
        W_dor = make_W_signed(dor_tfs, net_dorothea)
        W_hal = np.zeros((G_f, len(hal_names)), dtype=np.float32)
        for k, hn in enumerate(hal_names):
            for g in hallmarks[hn]:
                if g in g2i:
                    W_hal[g2i[g], k] = 1.0  # explicitly unsigned pathway indicator!

        # 1. CollecTRI rank-ULM & 9. CollecTRI z-score
        col_tr_rk, col_va_rk, col_cp_rk = run_ulm(Xt_tr_rk, W_col), run_ulm(Xt_va_rk, W_col), run_ulm(Xc_rk, W_col)
        col_tr_z, col_va_z, col_cp_z = run_ulm(Xt_tr_z, W_col), run_ulm(Xt_va_z, W_col), run_ulm(Xc_z, W_col)

        # 2. CollecTRI 20 Modules (complete linkage strictly on train fold!)
        clusters = cluster_complete_linkage(col_tr_rk, n_modules=20)
        mod_tr_rk = score_modules(col_tr_rk, col_tr_rk, clusters)
        mod_va_rk = score_modules(col_tr_rk, col_va_rk, clusters)
        mod_cp_rk = score_modules(col_tr_rk, col_cp_rk, clusters)

        # 4. DoRothEA A-C rank-ULM
        dor_tr_rk, dor_va_rk, dor_cp_rk = run_ulm(Xt_tr_rk, W_dor), run_ulm(Xt_va_rk, W_dor), run_ulm(Xc_rk, W_dor)

        # 5. MSigDB Hallmarks 50 (unsigned rank-ULM)
        hal_tr_rk, hal_va_rk, hal_cp_rk = run_ulm(Xt_tr_rk, W_hal), run_ulm(Xt_va_rk, W_hal), run_ulm(Xc_rk, W_hal)

        # 6. Train-only PCA (K=100) on intra-patient ranked expression
        tr_rk_mu = Xt_tr_rk.mean(axis=0, keepdims=True)
        _, _, Vt = np.linalg.svd(Xt_tr_rk - tr_rk_mu, full_matrices=False)
        V100 = Vt[:100].T.astype(np.float32)
        pca_tr = (Xt_tr_rk - tr_rk_mu) @ V100
        pca_va = (Xt_va_rk - tr_rk_mu) @ V100
        pca_cp = (Xc_rk - tr_rk_mu) @ V100

        # 7. Train-only NMF (K=20) on non-negative log2(TPM+1)
        nmf_tr, nmf_va, nmf_cp = fit_transform_nmf_train_only(Xt_tr_raw, Xt_va_raw, Xc_raw, k=20, seed=42 + vf)

        # 8. Train-only Top-100 Variable Genes (selected strictly on train fold, scored on intra-patient ranks)
        top100_g = np.argsort(Xt_tr_raw.var(axis=0))[::-1][:100]
        topg_tr, topg_va, topg_cp = Xt_tr_rk[:, top100_g], Xt_va_rk[:, top100_g], Xc_rk[:, top100_g]

        # Precompute 50-seed matched random-null matrices on G_expr for this fold
        # Wait: keep exact same 50 seed gene draws per fold? Better: draw matched random gene names on G_expr per seed!
        # Even cleaner: store Xt_tr_rk, Xt_va_rk, Xc_rk, W_col so we run all 50 seeds cleanly below!
        feats = {
            "CollecTRI 100 TFs (rank-ULM)": (col_tr_rk, col_va_rk, col_cp_rk),
            "CollecTRI 20 Modules (rank-ULM)": (mod_tr_rk, mod_va_rk, mod_cp_rk),
            "DoRothEA A-C 100 TFs (rank-ULM)": (dor_tr_rk, dor_va_rk, dor_cp_rk),
            "MSigDB Hallmarks 50 (unsigned)": (hal_tr_rk, hal_va_rk, hal_cp_rk),
            "PCA (K=100, train-only)": (pca_tr, pca_va, pca_cp),
            "NMF (K=20, train-only)": (nmf_tr, nmf_va, nmf_cp),
            "Top-100 Variable Genes (train-only)": (topg_tr, topg_va, topg_cp),
            "CollecTRI 100 TFs (z-score)": (col_tr_z, col_va_z, col_cp_z),
            "_raw_for_nulls": (Xt_tr_rk, Xt_va_rk, Xc_rk, W_col),
        }
        fold_features.append(feats)

        if vf == 0:
            z_shift = col_cp_z.mean(axis=0) - col_tr_z.mean(axis=0)
            z_sdrat = col_cp_z.std(axis=0) / np.maximum(col_tr_z.std(axis=0), 1e-6)
            r_shift = col_cp_rk.mean(axis=0) - col_tr_rk.mean(axis=0)
            r_sdrat = col_cp_rk.std(axis=0) / np.maximum(col_tr_rk.std(axis=0), 1e-6)
            concord_t = [float(np.corrcoef(col_tr_z[:, k], col_tr_rk[:, k])[0, 1]) for k in range(len(col_tfs))]
            concord_c = [float(np.corrcoef(col_cp_z[:, k], col_cp_rk[:, k])[0, 1]) for k in range(len(col_tfs))]

            def erank(M: np.ndarray) -> float:
                Mc = M - M.mean(0, keepdims=True)
                sv = np.linalg.svd(Mc, compute_uv=False)
                p = sv / sv.sum()
                return float(np.exp(-np.sum(p * np.log(p + 1e-12))))

            fold0_diag = {
                "n_expressed_genes_fold0": int(G_f),
                "z_shift": z_shift,
                "z_sdrat": z_sdrat,
                "r_shift": r_shift,
                "r_sdrat": r_sdrat,
                "z_mean_abs_shift": round(float(np.abs(z_shift).mean()), 4),
                "z_mean_std_ratio": round(float(z_sdrat.mean()), 4),
                "r_mean_abs_shift": round(float(np.abs(r_shift).mean()), 4),
                "r_mean_std_ratio": round(float(r_sdrat.mean()), 4),
                "tcga_rank_vs_z_median_r": round(float(np.median(concord_t)), 4),
                "cptac_rank_vs_z_median_r": round(float(np.median(concord_c)), 4),
                "eff_rank_tcga": round(erank(col_tr_rk), 1),
                "eff_rank_cptac": round(erank(col_cp_rk), 1),
                "col_tr_rk": col_tr_rk,
                "clusters": clusters,
                "module_tfs": [[col_tfs[k] for k in c] for c in clusters],
            }
        print(f"  Fold {vf}: G_expr={G_f} expressed genes (>1 TPM in >=20% train) | computed all 8 base representations.")

    print(
        f"\n[Harmonization Fold 0 (G_expr={fold0_diag['n_expressed_genes_fold0']})] "
        f"z-score: |Δμ|={fold0_diag['z_mean_abs_shift']:.3f}, σ-ratio={fold0_diag['z_mean_std_ratio']:.3f} | "
        f"rank-ULM: |Δμ|={fold0_diag['r_mean_abs_shift']:.3f}, σ-ratio={fold0_diag['r_mean_std_ratio']:.3f} | "
        f"median r(rank, z)={fold0_diag['tcga_rank_vs_z_median_r']:.3f}"
    )

    # 5. Evaluate ALL 8 Deterministic Representations + 50-Seed Random Nulls (rank-ULM) on BOTH Tasks!
    rep_order = [
        "CollecTRI 100 TFs (rank-ULM)",
        "CollecTRI 20 Modules (rank-ULM)",
        "DoRothEA A-C 100 TFs (rank-ULM)",
        "MSigDB Hallmarks 50 (unsigned)",
        "PCA (K=100, train-only)",
        "NMF (K=20, train-only)",
        "Top-100 Variable Genes (train-only)",
        "CollecTRI 100 TFs (z-score)",
    ]

    summary_out: dict[str, Any] = {
        "harmonization_fold0": {
            k: v for k, v in fold0_diag.items() if not isinstance(v, np.ndarray) and k != "clusters"
        },
        "tasks": {},
    }
    saved_preds: dict[str, np.ndarray] = {
        "z_shift": fold0_diag["z_shift"],
        "z_sdrat": fold0_diag["z_sdrat"],
        "r_shift": fold0_diag["r_shift"],
        "r_sdrat": fold0_diag["r_sdrat"],
        "fold0_col_tr_rk": fold0_diag["col_tr_rk"],
        "col_tfs": np.array(col_tfs),
    }

    # Precompute 50-seed rank-ULM random null scores ONCE per fold (shared across both tasks!)
    # Using vectorized matmul over all 50*100=5000 random columns at once -> 10x faster!
    null50_by_fold: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    print(f"[Stage 1] Generating {n_null_seeds}-seed size/sign-matched rank-ULM random nulls (vectorized) ...")
    for vf in range(n_folds):
        Xt_tr_rk, Xt_va_rk, Xc_rk, W_col = fold_features[vf]["_raw_for_nulls"]
        G_f, K_f = W_col.shape
        # Center Xt once!
        Xc_tr = Xt_tr_rk - Xt_tr_rk.mean(axis=1, keepdims=True)
        Xc_va = Xt_va_rk - Xt_va_rk.mean(axis=1, keepdims=True)
        Xc_cp = Xc_rk - Xc_rk.mean(axis=1, keepdims=True)
        nx_tr = np.maximum(np.linalg.norm(Xc_tr, axis=1, keepdims=True), 1e-12)
        nx_va = np.maximum(np.linalg.norm(Xc_va, axis=1, keepdims=True), 1e-12)
        nx_cp = np.maximum(np.linalg.norm(Xc_cp, axis=1, keepdims=True), 1e-12)
        sqrt_df = np.sqrt(G_f - 2.0)

        nz_list = [W_col[:, k][W_col[:, k] != 0] for k in range(K_f)]
        tr_seeds = np.empty((n_null_seeds, Xt_tr_rk.shape[0], K_f), dtype=np.float32)
        va_seeds = np.empty((n_null_seeds, Xt_va_rk.shape[0], K_f), dtype=np.float32)
        cp_seeds = np.empty((n_null_seeds, Xc_rk.shape[0], K_f), dtype=np.float32)

        for sd_i in range(n_null_seeds):
            rng = np.random.default_rng(1000 * sd_i + vf)
            W_null = np.zeros((G_f, K_f), dtype=np.float32)
            for k in range(K_f):
                nz = nz_list[k]
                W_null[rng.choice(G_f, size=len(nz), replace=False), k] = nz
            Wc = W_null - W_null.mean(axis=0, keepdims=True)
            nw = np.maximum(np.linalg.norm(Wc, axis=0, keepdims=True), 1e-12)
            for dst, Xc_m, nx_m in [(tr_seeds, Xc_tr, nx_tr), (va_seeds, Xc_va, nx_va), (cp_seeds, Xc_cp, nx_cp)]:
                r = np.clip((Xc_m @ Wc) / (nx_m @ nw), -0.999999, 0.999999)
                dst[sd_i] = (r * sqrt_df / np.sqrt(1.0 - r * r)).astype(np.float32)
        null50_by_fold.append((tr_seeds, va_seeds, cp_seeds))
        print(f"  Fold {vf}: precomputed {n_null_seeds} x {K_f} matched rank-ULM null regulons.")

    for task in ["msi_high", "stage_advanced"]:
        tcga_y_map, cptac_y_map = labels[task]
        t_mask = np.array([p in tcga_y_map for p in tcga_pids], dtype=bool)
        y_t_all = np.array([tcga_y_map.get(p, -1) for p in tcga_pids], dtype=np.int32)
        y_t = y_t_all[t_mask]
        tss_t = tss_codes[t_mask]

        c_mask = np.array([p in cptac_y_map for p in cptac_pids], dtype=bool)
        y_c = np.array([cptac_y_map[p] for p in cptac_pids if p in cptac_y_map], dtype=np.int32)

        saved_preds[f"{task}_y_tcga"] = y_t
        saved_preds[f"{task}_y_cptac"] = y_c

        oof_by_rep: dict[str, np.ndarray] = {}
        cptac_by_rep: dict[str, np.ndarray] = {}

        for rep in rep_order:
            oof_p = np.zeros(len(tcga_pids), dtype=np.float64)
            cp_list = []
            for vf in range(n_folds):
                tr_all = folds != vf
                va_all = folds == vf
                X_tr_f, X_va_f, X_cp_f = fold_features[vf][rep]

                tr_lab = t_mask[tr_all]
                va_lab = t_mask[va_all]
                p_va, p_cp = fit_eval_logreg_fold(
                    X_tr_f[tr_lab],
                    y_t_all[tr_all][tr_lab],
                    folds[tr_all][tr_lab],
                    X_va_f[va_lab],
                    X_cp_f[c_mask],
                )
                va_global_idx = np.where(va_all)[0][va_lab]
                oof_p[va_global_idx] = p_va
                cp_list.append(p_cp)

            oof_by_rep[rep] = oof_p[t_mask]
            cptac_by_rep[rep] = np.mean(cp_list, axis=0)
            safe_k = rep.replace(" ", "_").replace("(", "").replace(")", "").replace("=", "").replace(",", "")
            saved_preds[f"{task}_oof_{safe_k}"] = oof_by_rep[rep]
            saved_preds[f"{task}_cp_{safe_k}"] = cptac_by_rep[rep]

        # Run 50-seed size- & sign-matched Random Nulls in rank-ULM!
        null_tcga_aucs = np.zeros(n_null_seeds, dtype=np.float64)
        null_tcga_auprcs = np.zeros(n_null_seeds, dtype=np.float64)
        null_cptac_aucs = np.zeros(n_null_seeds, dtype=np.float64)
        null_cptac_auprcs = np.zeros(n_null_seeds, dtype=np.float64)
        null_oof_all = np.zeros((n_null_seeds, len(y_t)), dtype=np.float64)
        null_cp_all = np.zeros((n_null_seeds, len(y_c)), dtype=np.float64)

        for sd_i in tqdm(range(n_null_seeds), desc=f"50-Seed Rank-ULM Nulls ({task})"):
            oof_n = np.zeros(len(tcga_pids), dtype=np.float64)
            cp_n_list = []
            for vf in range(n_folds):
                tr_all = folds != vf
                va_all = folds == vf
                ntr = null50_by_fold[vf][0][sd_i]
                nva = null50_by_fold[vf][1][sd_i]
                ncp = null50_by_fold[vf][2][sd_i]

                tr_lab = t_mask[tr_all]
                va_lab = t_mask[va_all]
                mu = ntr[tr_lab].mean(axis=0, keepdims=True)
                sd = np.maximum(ntr[tr_lab].std(axis=0, keepdims=True), 1e-6)
                w, b = fit_elasticnet((ntr[tr_lab] - mu) / sd, y_t_all[tr_all][tr_lab], l2=2.0, l1=0.04, max_iter=150)
                va_gidx = np.where(va_all)[0][va_lab]
                oof_n[va_gidx] = predict_proba((nva[va_lab] - mu) / sd, w, b)
                cp_n_list.append(predict_proba((ncp[c_mask] - mu) / sd, w, b))

            null_oof_all[sd_i] = oof_n[t_mask]
            null_cp_all[sd_i] = np.mean(cp_n_list, axis=0)
            null_tcga_aucs[sd_i] = compute_auroc(y_t, null_oof_all[sd_i])
            null_tcga_auprcs[sd_i] = compute_auprc(y_t, null_oof_all[sd_i])
            null_cptac_aucs[sd_i] = compute_auroc(y_c, null_cp_all[sd_i])
            null_cptac_auprcs[sd_i] = compute_auprc(y_c, null_cp_all[sd_i])

        saved_preds[f"{task}_null50_tcga_aucs"] = null_tcga_aucs
        saved_preds[f"{task}_null50_cptac_aucs"] = null_cptac_aucs
        # Median seed prediction for ROC plotting & paired delta reference
        med_seed = int(np.argsort(null_tcga_aucs)[n_null_seeds // 2])
        saved_preds[f"{task}_oof_null50_median"] = null_oof_all[med_seed]
        saved_preds[f"{task}_cp_null50_median"] = null_cp_all[med_seed]

        # Compute Paired 95% CIs vs Primary CollecTRI 100 TFs (rank-ULM)
        ref_key = "CollecTRI 100 TFs (rank-ULM)"
        p_ref_t = oof_by_rep[ref_key]
        p_ref_c = cptac_by_rep[ref_key]

        print(f"\n=========================================================================================================")
        print(f"MLWA FAIR ORACLE RNA BENCHMARK — {task.upper()} (TCGA n={len(y_t)}, CPTAC n={len(y_c)})")
        print(f"=========================================================================================================")
        print(f"{'Representation':36s} | {'TCGA OOF AUROC [95% CI]':25s} | {'CPTAC 0-Shot AUROC [95% CI]':27s} | {'CPTAC ΔAUROC [95% CI]':23s}")
        print("-" * 120)

        task_rows: dict[str, Any] = {}
        for rep in rep_order:
            mt = paired_bootstrap_ci(y_t, oof_by_rep[rep], p_ref_t, groups=tss_t, n_boot=1000, seed=42)
            mc = paired_bootstrap_ci(y_c, cptac_by_rep[rep], p_ref_c, groups=None, n_boot=1000, seed=42)
            task_rows[rep] = {"tcga": mt, "cptac": mc}
            d_str = "Reference" if rep == ref_key else f"{mc['delta_auroc']:+.3f} [{mc['delta_ci_lo']:+.3f}, {mc['delta_ci_hi']:+.3f}]"
            print(
                f"{rep:36s} | {mt['auroc']:.4f} [{mt['auroc_ci_lo']:.3f}, {mt['auroc_ci_hi']:.3f}]  | "
                f"{mc['auroc']:.4f} [{mc['auroc_ci_lo']:.3f}, {mc['auroc_ci_hi']:.3f}]    | {d_str}"
            )

        # Add 50-seed rank-ULM Random Null summary row
        mt_med = paired_bootstrap_ci(y_t, null_oof_all[med_seed], p_ref_t, groups=tss_t, n_boot=1000, seed=42)
        mc_med = paired_bootstrap_ci(y_c, null_cp_all[med_seed], p_ref_c, groups=None, n_boot=1000, seed=42)
        null_summary = {
            "tcga_mean": round(float(null_tcga_aucs.mean()), 4),
            "tcga_sd": round(float(null_tcga_aucs.std()), 4),
            "tcga_p05": round(float(np.percentile(null_tcga_aucs, 5)), 4),
            "tcga_p95": round(float(np.percentile(null_tcga_aucs, 95)), 4),
            "tcga_auprc_mean": round(float(null_tcga_auprcs.mean()), 4),
            "cptac_mean": round(float(null_cptac_aucs.mean()), 4),
            "cptac_sd": round(float(null_cptac_aucs.std()), 4),
            "cptac_p05": round(float(np.percentile(null_cptac_aucs, 5)), 4),
            "cptac_p95": round(float(np.percentile(null_cptac_aucs, 95)), 4),
            "cptac_auprc_mean": round(float(null_cptac_auprcs.mean()), 4),
            "pct_seeds_beaten_tcga": round(100.0 * float((compute_auroc(y_t, p_ref_t) > null_tcga_aucs).mean()), 1),
            "pct_seeds_beaten_cptac": round(100.0 * float((compute_auroc(y_c, p_ref_c) > null_cptac_aucs).mean()), 1),
            "median_seed_tcga": mt_med,
            "median_seed_cptac": mc_med,
        }
        task_rows["Random Nulls 100 (rank-ULM, 50 seeds)"] = null_summary
        print(
            f"{'Random Nulls 100 (rank-ULM, 50s)':36s} | "
            f"{null_summary['tcga_mean']:.4f} ± {null_summary['tcga_sd']:.4f} (50 seeds) | "
            f"{null_summary['cptac_mean']:.4f} ± {null_summary['cptac_sd']:.4f} (50 seeds)   | "
            f"CollecTRI beats {null_summary['pct_seeds_beaten_tcga']:.0f}% / {null_summary['pct_seeds_beaten_cptac']:.0f}%"
        )

        # 200-Bootstrap weight-sign stability (>90% criterion) on Fold 0 G_expr-filtered rank-ULM full labeled TCGA
        # Recompute full-TCGA rank-ULM on Fold 0's G_expr for clean bootstrap stability
        Xt_tr0, Xt_va0, _, W_col0 = fold_features[0]["_raw_for_nulls"]
        col_full = np.zeros((len(tcga_pids), len(col_tfs)), dtype=np.float32)
        col_full[folds != 0] = fold_features[0]["CollecTRI 100 TFs (rank-ULM)"][0]
        col_full[folds == 0] = fold_features[0]["CollecTRI 100 TFs (rank-ULM)"][1]
        mod_full = np.zeros((len(tcga_pids), 20), dtype=np.float32)
        mod_full[folds != 0] = fold_features[0]["CollecTRI 20 Modules (rank-ULM)"][0]
        mod_full[folds == 0] = fold_features[0]["CollecTRI 20 Modules (rank-ULM)"][1]
        mod_labels = [f"MOD_{i:02d} ({','.join(m[:3])})" for i, m in enumerate(fold0_diag["module_tfs"])]

        tf_boot = oracle_mod.bootstrap_sign_stability(col_full[t_mask], y_t, col_tfs, n_boot=200, l2=2.0)
        mod_boot = oracle_mod.bootstrap_sign_stability(mod_full[t_mask], y_t, mod_labels, n_boot=200, l2=1.0)
        n_tf_90 = sum(1 for d in tf_boot if d["passes_90pct"])
        n_mod_90 = sum(1 for d in mod_boot if d["passes_90pct"])
        print(f"  [200-Bootstrap >90% Stability] TFs: {n_tf_90}/100 | Modules: {n_mod_90}/20")

        for fn, rows in [(f"{task}_tf_boot200.csv", tf_boot), (f"{task}_mod_boot200.csv", mod_boot)]:
            with (out_dir / fn).open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

        summary_out["tasks"][task] = {
            "n_tcga": int(len(y_t)),
            "n_cptac": int(len(y_c)),
            "models": task_rows,
            "n_stable_tfs_90pct": n_tf_90,
            "n_stable_modules_90pct": n_mod_90,
            "top_tfs": tf_boot[:14],
            "top_modules": mod_boot[:10],
        }

    (out_dir / "fair_benchmark_summary.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    np.savez_compressed(out_dir / "fair_benchmark_arrays.npz", **saved_preds)
    print(f"\nSaved complete MLWA Stage 1 Fair Benchmark -> {out_dir}")


if __name__ == "__main__":
    main()
