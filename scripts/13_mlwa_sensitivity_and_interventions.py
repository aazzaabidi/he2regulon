#!/usr/bin/env python3
"""Local CPU MLWA sensitivity, multicollinearity, correlation-structure, and concept-intervention analyses.

Computes strictly from saved v6 full-cohort predictions & Stage 1 arrays (zero GPU required):
  1. Sensitivity analysis excluding Fold 0 (Folds 1-4, 36 hospitals) + per-hospital macro-average AUROC
  2. Stage 1 cross-cohort inter-regulon correlation matrix preservation (rank-ULM vs. z-score)
  3. Multicollinearity audit between the 8 bulk-RNA composition/site covariates and the 100 CollecTRI regulons
  4. Sensitivity to concept pool dimension K in {25, 50, 75, 100} (Stage 1 RNA-oracle & Stage 4 H&E CBM)
  5. Individual fold-model evaluation vs. 5-fold ensemble on CPTAC-2 (MSI-H)
  6. Stage 4 operational concept intervention / knockout (top-k vs. random-k vs. bottom-k TFs)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
V6_DIR = ROOT / "results" / "v6_real_results"
OUT_JSON = V6_DIR / "mlwa_sensitivity_checks.json"


def auroc_np(y: np.ndarray, s: np.ndarray) -> float:
    pos = y == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    # Handle ties with average ranks
    s_sorted = s[order]
    n = len(s)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def site_block_delta_ci(
    y: np.ndarray,
    s_a: np.ndarray,
    s_ref: np.ndarray,
    tss: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, list[float], list[float]]:
    rng = np.random.default_rng(seed)
    uniq = np.unique(tss)
    by_site = [np.where(tss == u)[0] for u in uniq]
    auc_a = auroc_np(y, s_a)
    delta_pt = auc_a - auroc_np(y, s_ref)
    ba, bd = [], []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([by_site[p] for p in pick])
        if y[idx].min() == y[idx].max():
            continue
        aa = auroc_np(y[idx], s_a[idx])
        ar = auroc_np(y[idx], s_ref[idx])
        ba.append(aa)
        bd.append(aa - ar)
    return (
        round(auc_a, 4),
        [round(float(np.percentile(ba, 2.5)), 4), round(float(np.percentile(ba, 97.5)), 4)],
        [round(float(np.percentile(bd, 2.5)), 4), round(float(np.percentile(bd, 97.5)), 4)],
    )


def fit_elasticnet_logreg_np(
    X: np.ndarray,
    y: np.ndarray,
    C: float = 0.03,
    l1_ratio: float = 0.30,
    max_iter: int = 2500,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Balanced-weight ElasticNet logistic regression via FISTA proximal gradient (pure NumPy)."""
    mu = X.mean(axis=0, keepdims=True)
    sd = np.maximum(X.std(axis=0, keepdims=True), 1e-6)
    Xs = (X - mu) / sd
    N, D = Xs.shape
    n_pos = max(1, int((y == 1).sum()))
    n_neg = max(1, int((y == 0).sum()))
    sw = np.where(y == 1, N / (2.0 * n_pos), N / (2.0 * n_neg))

    lam_l1 = (1.0 / C) * l1_ratio / N
    lam_l2 = (1.0 / C) * (1.0 - l1_ratio) / N
    # Smooth Lipschitz bound L = 0.25 * max(sw) * ||Xs||_2^2 / N + lam_l2
    smax = float(np.linalg.norm(Xs, ord=2))
    L = 0.25 * float(sw.max()) * (smax * smax) / N + lam_l2 + 1e-6
    step = 1.0 / L

    w = np.zeros(D, dtype=np.float64)
    b = 0.0
    yk_w = w.copy()
    yk_b = 0.0
    t = 1.0

    for _ in range(max_iter):
        z = np.clip(Xs @ yk_w + yk_b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        err = sw * (p - y) / N
        gw = Xs.T @ err + lam_l2 * yk_w
        gb = float(err.sum())

        w_tmp = yk_w - step * gw
        w_new = np.sign(w_tmp) * np.maximum(np.abs(w_tmp) - step * lam_l1, 0.0)
        b_new = yk_b - step * gb

        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        mom = (t - 1.0) / t_new
        yk_w = w_new + mom * (w_new - w)
        yk_b = b_new + mom * (b_new - b)
        if np.max(np.abs(w_new - w)) < 1e-7 and abs(b_new - b) < 1e-7:
            w, b = w_new, b_new
            break
        w, b, t = w_new, b_new, t_new

    return w, float(b), mu.ravel(), sd.ravel()


def build_comp_matrix(pids: np.ndarray) -> np.ndarray:
    """Reconstruct exact 8-D bulk-RNA composition + anatomical-site confounder matrix C on TCGA."""
    expr_npz = np.load(ROOT / "data/processed/tcga_crc_expr_log2tpm.npz", allow_pickle=True)
    epids = expr_npz["patient_ids"].astype(str)
    gnames = [str(g) for g in expr_npz["gene_names"]]
    X_expr = expr_npz["X_log2tpm"]
    pid_to_i = {p: i for i, p in enumerate(epids)}
    g_to_j = {g: j for j, g in enumerate(gnames)}

    markers = {
        "epi": ["EPCAM", "KRT8", "KRT18", "KRT19", "CDH1", "CLDN4"],
        "stroma": ["COL1A1", "COL1A2", "COL3A1", "FN1", "FAP", "ACTA2", "VIM", "DCN"],
        "tcell": ["CD3D", "CD3E", "CD3G", "CD8A", "CD8B", "CD2", "TRAC"],
        "bcell": ["CD19", "CD79A", "MS4A1", "BANK1", "CD79B"],
        "macro": ["CD68", "CD163", "CSF1R", "MSR1", "MARCO", "C1QA"],
    }
    conf_map: dict[str, str] = {}
    with (ROOT / "data/manifests/tcga_crc_confounders.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            conf_map[row["patient_id"]] = row.get("anatomical_region", "")

    C = np.zeros((len(pids), 8), dtype=np.float64)
    for idx_m, (_, genes) in enumerate(markers.items()):
        cols = [g_to_j[g] for g in genes if g in g_to_j]
        for i, p in enumerate(pids):
            if p in pid_to_i and cols:
                C[i, idx_m] = float(np.mean(X_expr[pid_to_i[p], cols]))
    for i, p in enumerate(pids):
        reg = conf_map.get(p, "")
        C[i, 5] = 1.0 if reg == "Right Colon" else 0.0
        C[i, 6] = 1.0 if reg == "Left Colon" else 0.0
        C[i, 7] = 1.0 if reg == "Rectum" else 0.0
    # Standardize continuous composition columns
    for j in range(5):
        C[:, j] = (C[:, j] - C[:, j].mean()) / max(float(C[:, j].std()), 1e-6)
    return C


def main() -> None:
    z = np.load(V6_DIR / "oof_and_cptac_predictions.npz", allow_pickle=True)
    tcga_pids = z["tcga_pids"].astype(str)
    tf_names = [str(t) for t in z["tf_names"]]
    folds = z["folds"].astype(int)
    y_msi = z["y_msi"].astype(int)
    y_cp_msi = z["y_cp_msi"].astype(int)
    R_tr = z["R_tcga_true"].astype(np.float64)
    R_pr = z["R_tcga_pred"].astype(np.float64)
    R_cp_tr = z["R_cptac_true"].astype(np.float64)
    R_cp_pr = z["R_cptac_pred"].astype(np.float64)

    # Map TCGA patient -> TSS code
    tss_map: dict[str, str] = {}
    with (ROOT / "data/splits/tcga_crc_tss_msi_balanced_5fold.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tss_map[row["patient_id"]] = row["tss_code"]
    tss = np.array([tss_map.get(p, "UNK") for p in tcga_pids])

    results: dict[str, object] = {}

    # ------------------------------------------------------------------
    # 1. Sensitivity excluding Fold 0 (Folds 1-4, 36 centers) + Macro TSS
    # ------------------------------------------------------------------
    m_all = y_msi >= 0
    m_nof0 = (y_msi >= 0) & (folds != 0)
    models = {
        "tf_only": z["l_msi_tf"],
        "pca_cbm": z["l_msi_pca"],
        "random_regulon_cbm": z["l_msi_rnd"],
        "linear_probe_musig": z["l_msi_lp"],
        "combined": z["l_msi_comb"],
        "blackbox": z["l_msi_bb"],
        "meanpool_mlp": z["l_msi_mlp"],
    }
    sens_nof0: dict[str, object] = {
        "n_patients_folds1_4": int(m_nof0.sum()),
        "n_msi_h_folds1_4": int((y_msi[m_nof0] == 1).sum()),
        "n_hospitals_folds1_4": int(len(np.unique(tss[m_nof0]))),
        "models": {},
    }
    ref_nof0 = models["blackbox"][m_nof0]
    for name, logits in models.items():
        auc, ci, dci = site_block_delta_ci(y_msi[m_nof0], logits[m_nof0], ref_nof0, tss[m_nof0])
        delta = round(auc - auroc_np(y_msi[m_nof0], ref_nof0), 4)
        sens_nof0["models"][name] = {
            "auroc": auc,
            "auroc_ci_95": ci,
            "delta_vs_abmil": delta,
            "delta_ci_95": dci,
        }

    # Macro-average AUROC across all TCGA hospitals with >=2 MSI-H and >=2 MSS
    elig_sites = [
        s for s in np.unique(tss[m_all])
        if ((tss[m_all] == s) & (y_msi[m_all] == 1)).sum() >= 2
        and ((tss[m_all] == s) & (y_msi[m_all] == 0)).sum() >= 2
    ]
    macro_tss = {"n_eligible_hospitals": len(elig_sites), "eligible_sites": list(elig_sites), "models": {}}
    for name, logits in models.items():
        per_site = [auroc_np(y_msi[m_all][tss[m_all] == s], logits[m_all][tss[m_all] == s]) for s in elig_sites]
        macro_tss["models"][name] = {
            "macro_auroc_mean": round(float(np.mean(per_site)), 4),
            "macro_auroc_sd": round(float(np.std(per_site)), 4),
            "macro_auroc_median": round(float(np.median(per_site)), 4),
        }
    results["fold0_exclusion_and_macro_tss"] = {"excluding_fold0": sens_nof0, "macro_across_hospitals": macro_tss}

    # ------------------------------------------------------------------
    # 2. Stage 1 Cross-Cohort Inter-Regulon Correlation Structure Preservation
    # ------------------------------------------------------------------
    z1 = np.load(ROOT / "data/processed/stage1_v2_fold0.npz", allow_pickle=True)
    iu = np.triu_indices(100, k=1)
    corr_pres = {}
    for mode, tk, ck in [("rank_ulm", "tcga_tf_rank", "cptac_tf_rank"), ("z_score", "tcga_tf_z", "cptac_tf_z")]:
        c_tcga = np.corrcoef(z1[tk], rowvar=False)[iu]
        c_cptac = np.corrcoef(z1[ck], rowvar=False)[iu]
        r_mat = float(np.corrcoef(c_tcga, c_cptac)[0, 1])
        mad = float(np.mean(np.abs(c_tcga - c_cptac)))
        corr_pres[mode] = {
            "n_tf_pairs": int(len(c_tcga)),
            "inter_regulon_corr_preservation_r": round(r_mat, 4),
            "mean_abs_corr_diff": round(mad, 4),
        }
    results["stage1_inter_regulon_structure"] = corr_pres

    # ------------------------------------------------------------------
    # 3. Multicollinearity Audit: 8 Composition/Site Covariates vs 100 TFs
    # ------------------------------------------------------------------
    C = build_comp_matrix(tcga_pids)
    t2_rows = list(csv.DictReader((V6_DIR / "stage2_disentanglement_tcga.csv").open("r", encoding="utf-8")))
    sig_both_set = {r["tf"] for r in t2_rows if r["sig_beyond_comp_ridge"] == "True" and r["sig_beyond_comp_gbdt"] == "True"}
    ns_set = {r["tf"] for r in t2_rows if r["sig_beyond_comp_ridge"] != "True" and r["sig_beyond_comp_gbdt"] != "True"}

    A_ols = np.column_stack([np.ones(len(C)), C])
    r2_in_sample, max_abs_r = [], []
    r2_sig_both, r2_ns = [], []
    for k, tf in enumerate(tf_names):
        y_k = R_tr[:, k]
        beta, *_ = np.linalg.lstsq(A_ols, y_k, rcond=None)
        yhat = A_ols @ beta
        r2k = 1.0 - float(np.sum((y_k - yhat) ** 2) / np.sum((y_k - y_k.mean()) ** 2))
        mr = float(np.max([abs(np.corrcoef(y_k, C[:, j])[0, 1]) for j in range(C.shape[1])]))
        r2_in_sample.append(r2k)
        max_abs_r.append(mr)
        if tf in sig_both_set:
            r2_sig_both.append(r2k)
        elif tf in ns_set:
            r2_ns.append(r2k)
    results["stage2_composition_multicollinearity"] = {
        "all_100_tfs_ols_r2_median": round(float(np.median(r2_in_sample)), 4),
        "all_100_tfs_ols_r2_iqr": [round(float(np.percentile(r2_in_sample, 25)), 4), round(float(np.percentile(r2_in_sample, 75)), 4)],
        "all_100_tfs_max_abs_r_median": round(float(np.median(max_abs_r)), 4),
        "all_100_tfs_max_abs_r_max": round(float(np.max(max_abs_r)), 4),
        "sig_both_46_ols_r2_median": round(float(np.median(r2_sig_both)), 4),
        "not_sig_23_ols_r2_median": round(float(np.median(r2_ns)), 4),
    }

    # ------------------------------------------------------------------
    # 4. Sensitivity to Concept Dimension K in {25, 50, 75, 100}
    #    (frozen external coverage ordering: tf_names[:K], with exact
    #     training-fold reliability gate r > 0.30, zero leakage)
    # ------------------------------------------------------------------
    m_cp = y_cp_msi >= 0
    k_sweep = {}
    for K_sub in (25, 50, 75, 100):
        oof_he = np.zeros(len(y_msi), dtype=np.float64)
        oof_rna = np.zeros(len(y_msi), dtype=np.float64)
        cp_he_folds = []
        cp_rna_folds = []
        n_active_folds = []
        for f in range(5):
            tr_m = (folds != f) & (y_msi >= 0)
            va_m = (folds == f) & (y_msi >= 0)
            # Training-fold reliability gate r(R_pred_tr, R_true_tr) > 0.30
            r_tr_sub = np.array([
                float(np.corrcoef(R_pr[tr_m, k], R_tr[tr_m, k])[0, 1]) for k in range(K_sub)
            ])
            gate = r_tr_sub > 0.30
            if gate.sum() < 5:
                gate = np.argsort(-r_tr_sub)[: max(5, K_sub // 2)]
                gmask = np.zeros(K_sub, dtype=bool); gmask[gate] = True; gate = gmask
            n_active_folds.append(int(gate.sum()))

            w_h, b_h, mu_h, sd_h = fit_elasticnet_logreg_np(R_pr[tr_m, :K_sub][:, gate], y_msi[tr_m])
            oof_he[va_m] = ((R_pr[va_m, :K_sub][:, gate] - mu_h) / sd_h) @ w_h + b_h
            cp_he_folds.append(((R_cp_pr[m_cp, :K_sub][:, gate] - mu_h) / sd_h) @ w_h + b_h)

            w_r, b_r, mu_r, sd_r = fit_elasticnet_logreg_np(R_tr[tr_m, :K_sub], y_msi[tr_m])
            oof_rna[va_m] = ((R_tr[va_m, :K_sub] - mu_r) / sd_r) @ w_r + b_r
            cp_rna_folds.append(((R_cp_tr[m_cp, :K_sub] - mu_r) / sd_r) @ w_r + b_r)

        cp_he_ens = np.mean(cp_he_folds, axis=0)
        cp_rna_ens = np.mean(cp_rna_folds, axis=0)
        k_sweep[f"K_{K_sub}"] = {
            "mean_active_tfs_after_gate": round(float(np.mean(n_active_folds)), 1),
            "stage4_he_tcga_auroc": round(auroc_np(y_msi[m_all], oof_he[m_all]), 4),
            "stage4_he_cptac_ens_auroc": round(auroc_np(y_cp_msi[m_cp], cp_he_ens), 4),
            "stage4_he_cptac_indiv_folds": [round(auroc_np(y_cp_msi[m_cp], lg), 4) for lg in cp_he_folds],
            "stage4_he_cptac_indiv_mean_sd": [
                round(float(np.mean([auroc_np(y_cp_msi[m_cp], lg) for lg in cp_he_folds])), 4),
                round(float(np.std([auroc_np(y_cp_msi[m_cp], lg) for lg in cp_he_folds])), 4),
            ],
            "stage1_rna_tcga_auroc": round(auroc_np(y_msi[m_all], oof_rna[m_all]), 4),
            "stage1_rna_cptac_ens_auroc": round(auroc_np(y_cp_msi[m_cp], cp_rna_ens), 4),
        }
    results["concept_dimension_K_sweep_and_indiv_cptac"] = k_sweep

    # ------------------------------------------------------------------
    # 5. Operational Concept Intervention / Knockout on Gated Stage 4 (K=100)
    # ------------------------------------------------------------------
    fold_models = []
    base_tcga_oof = np.zeros(len(y_msi), dtype=np.float64)
    base_cp_folds = []
    for f in range(5):
        tr_m = (folds != f) & (y_msi >= 0)
        va_m = (folds == f) & (y_msi >= 0)
        r_tr_all = np.array([
            float(np.corrcoef(R_pr[tr_m, k], R_tr[tr_m, k])[0, 1]) for k in range(100)
        ])
        gate = r_tr_all > 0.30
        w_sub, b, mu_sub, sd_sub = fit_elasticnet_logreg_np(R_pr[tr_m][:, gate], y_msi[tr_m])
        w = np.zeros(100, dtype=np.float64)
        mu = R_pr[tr_m].mean(axis=0)
        sd = np.maximum(R_pr[tr_m].std(axis=0), 1e-6)
        w[gate] = w_sub
        mu[gate] = mu_sub
        sd[gate] = sd_sub
        fold_models.append((w, b, mu, sd, gate))
        base_tcga_oof[va_m] = ((R_pr[va_m] - mu) / sd) @ w + b
        base_cp_folds.append(((R_cp_pr[m_cp] - mu) / sd) @ w + b)

    base_tcga_auc = auroc_np(y_msi[m_all], base_tcga_oof[m_all])
    base_cp_ens = np.mean(base_cp_folds, axis=0)
    base_cp_auc = auroc_np(y_cp_msi[m_cp], base_cp_ens)

    rng = np.random.default_rng(42)
    interventions = {
        "baseline_tcga_auroc": round(base_tcga_auc, 4),
        "baseline_cptac_auroc": round(base_cp_auc, 4),
        "top_driver_tfs_mean_abs_weight": [
            (tf_names[idx], round(float(np.mean([abs(fm[0][idx]) for fm in fold_models])), 4))
            for idx in np.argsort(-np.mean([np.abs(fm[0]) for fm in fold_models], axis=0))[:10]
        ],
        "knockout_k": {},
    }
    for k_ko in (1, 3, 5, 10, 20):
        # Top-k knockout (per-fold highest |w_j| set to training mean => standardized 0)
        ko_top_tcga = np.zeros(len(y_msi), dtype=np.float64)
        ko_bot_tcga = np.zeros(len(y_msi), dtype=np.float64)
        ko_top_cp_f, ko_bot_cp_f = [], []
        for f in range(5):
            w, b, mu, sd, gate = fold_models[f]
            va_m = (folds == f) & (y_msi >= 0)
            active_idx = np.where(gate)[0]
            ord_desc = active_idx[np.argsort(-np.abs(w[active_idx]))]
            top_idx = ord_desc[:k_ko]
            bot_idx = ord_desc[-k_ko:]

            Xt = (R_pr[va_m] - mu) / sd
            Xc = (R_cp_pr[m_cp] - mu) / sd

            Xt_top = Xt.copy(); Xt_top[:, top_idx] = 0.0
            Xt_bot = Xt.copy(); Xt_bot[:, bot_idx] = 0.0
            Xc_top = Xc.copy(); Xc_top[:, top_idx] = 0.0
            Xc_bot = Xc.copy(); Xc_bot[:, bot_idx] = 0.0

            ko_top_tcga[va_m] = Xt_top @ w + b
            ko_bot_tcga[va_m] = Xt_bot @ w + b
            ko_top_cp_f.append(Xc_top @ w + b)
            ko_bot_cp_f.append(Xc_bot @ w + b)

        # 50-seed random-k knockout (sampled from active gated TFs)
        rnd_tcga_aucs, rnd_cp_aucs, rnd_tcga_dl = [], [], []
        for _ in range(50):
            ko_r_tcga = np.zeros(len(y_msi), dtype=np.float64)
            ko_r_cp_f = []
            for f in range(5):
                w, b, mu, sd, gate = fold_models[f]
                active_idx = np.where(gate)[0]
                ridx = rng.choice(active_idx, size=min(k_ko, len(active_idx)), replace=False)
                va_m = (folds == f) & (y_msi >= 0)
                Xt = (R_pr[va_m] - mu) / sd; Xt[:, ridx] = 0.0
                Xc = (R_cp_pr[m_cp] - mu) / sd; Xc[:, ridx] = 0.0
                ko_r_tcga[va_m] = Xt @ w + b
                ko_r_cp_f.append(Xc @ w + b)
            rnd_tcga_aucs.append(auroc_np(y_msi[m_all], ko_r_tcga[m_all]))
            rnd_cp_aucs.append(auroc_np(y_cp_msi[m_cp], np.mean(ko_r_cp_f, axis=0)))
            rnd_tcga_dl.append(float(np.median(np.abs(ko_r_tcga[m_all] - base_tcga_oof[m_all]))))

        top_cp_ens = np.mean(ko_top_cp_f, axis=0)
        bot_cp_ens = np.mean(ko_bot_cp_f, axis=0)
        interventions["knockout_k"][f"k_{k_ko}"] = {
            "top_k_tcga_auroc": round(auroc_np(y_msi[m_all], ko_top_tcga[m_all]), 4),
            "top_k_tcga_delta": round(auroc_np(y_msi[m_all], ko_top_tcga[m_all]) - base_tcga_auc, 4),
            "top_k_tcga_med_abs_dlogit": round(float(np.median(np.abs(ko_top_tcga[m_all] - base_tcga_oof[m_all]))), 4),
            "top_k_cptac_auroc": round(auroc_np(y_cp_msi[m_cp], top_cp_ens), 4),
            "top_k_cptac_delta": round(auroc_np(y_cp_msi[m_cp], top_cp_ens) - base_cp_auc, 4),
            "random_k_tcga_auroc_mean": round(float(np.mean(rnd_tcga_aucs)), 4),
            "random_k_tcga_delta_mean": round(float(np.mean(rnd_tcga_aucs) - base_tcga_auc), 4),
            "random_k_tcga_med_abs_dlogit": round(float(np.mean(rnd_tcga_dl)), 4),
            "random_k_cptac_auroc_mean": round(float(np.mean(rnd_cp_aucs)), 4),
            "bottom_k_tcga_auroc": round(auroc_np(y_msi[m_all], ko_bot_tcga[m_all]), 4),
            "bottom_k_cptac_auroc": round(auroc_np(y_cp_msi[m_cp], bot_cp_ens), 4),
        }
    results["stage4_concept_interventions"] = interventions

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"\n[SAVED] {OUT_JSON}")


if __name__ == "__main__":
    main()
