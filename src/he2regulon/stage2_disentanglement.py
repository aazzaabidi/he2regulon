"""Stage 2: Leakage-Free Linear & Nonlinear Composition Disentanglement (MLWA Specs).

Implements:
  - Linear (Ridge) AND nonlinear (GBDT via scikit-learn when available) composition-only null m_k(c)
    and joint model h_k(r_hat, c) -> out-of-fold incremental Delta R^2_k
  - Direct residualized predictability R^2_res,k
  - Within-class correlations corr(r_hat_k, r_k | y = c) separately in MSI-H (1) and MSS (0) with 95% CIs
  - Matched-pairs test: pairs with near-identical composition ||c_i - c_j|| <= eps but divergent TF r_k
  - Site-stratified paired block-bootstrap (1,000 iterations) + Benjamini-Hochberg FDR (q < 0.05)
  - External zero-shot evaluation (CPTAC) stratified by FFPE vs. fresh-frozen preservation type
"""

from __future__ import annotations

from typing import Any

import numpy as np


def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def pearson_r_np(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    ac = a - a.mean()
    bc = b - b.mean()
    denom = float(np.linalg.norm(ac) * np.linalg.norm(bc))
    return float(np.dot(ac, bc) / denom) if denom > 1e-12 else 0.0


def fit_ridge_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    alphas: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0),
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Fit Ridge regression with inner group-CV alpha selection. Returns (w, intercept, mu_x, sd_x)."""
    mu_x = X.mean(axis=0, keepdims=True)
    sd_x = np.maximum(X.std(axis=0, keepdims=True), 1e-6)
    Xs = (X - mu_x) / sd_x
    N, D = Xs.shape
    uniq_g = np.unique(groups)

    best_alpha, best_mse = alphas[0], float("inf")
    if len(uniq_g) >= 2:
        for alpha in alphas:
            preds = np.zeros(N, dtype=np.float64)
            for g in uniq_g:
                tr = groups != g
                va = groups == g
                if tr.sum() < 3 or va.sum() == 0:
                    continue
                Xtr, ytr = Xs[tr], y[tr]
                yc = ytr - ytr.mean()
                A = Xtr.T @ Xtr + alpha * np.eye(D)
                w_in = np.linalg.solve(A, Xtr.T @ yc)
                preds[va] = ytr.mean() + Xs[va] @ w_in
            mse = float(np.mean((y - preds) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_alpha = alpha

    yc = y - y.mean()
    w = np.linalg.solve(Xs.T @ Xs + best_alpha * np.eye(D), Xs.T @ yc)
    return w, float(y.mean()), mu_x, sd_x


def predict_ridge(X: np.ndarray, w: np.ndarray, b: float, mu_x: np.ndarray, sd_x: np.ndarray) -> np.ndarray:
    return b + ((X - mu_x) / sd_x) @ w


def fit_predict_gbdt_cv(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    X_va: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """Nonlinear Gradient Boosted Decision Tree regressor tuned strictly inside the training fold."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    uniq_g = np.unique(groups_tr)
    grid = [(2, 0.05, 80), (3, 0.05, 80), (3, 0.03, 120)]
    best_cfg, best_mse = grid[0], float("inf")

    if len(uniq_g) >= 2:
        for depth, lr, max_iter in grid:
            oof = np.zeros(len(y_tr), dtype=np.float64)
            for g in uniq_g:
                tr = groups_tr != g
                va = groups_tr == g
                if tr.sum() < 10 or va.sum() == 0:
                    continue
                m = HistGradientBoostingRegressor(
                    max_depth=depth,
                    learning_rate=lr,
                    max_iter=max_iter,
                    l2_regularization=1.0,
                    min_samples_leaf=15,
                    random_state=seed,
                )
                m.fit(X_tr[tr], y_tr[tr])
                oof[va] = m.predict(X_tr[va])
            mse = float(np.mean((y_tr - oof) ** 2))
            if mse < best_mse:
                best_mse, best_cfg = mse, (depth, lr, max_iter)

    depth, lr, max_iter = best_cfg
    model = HistGradientBoostingRegressor(
        max_depth=depth,
        learning_rate=lr,
        max_iter=max_iter,
        l2_regularization=1.0,
        min_samples_leaf=15,
        random_state=seed,
    )
    model.fit(X_tr, y_tr)
    return model.predict(X_va)


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    ranked_p = pvals[order]
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = min(prev, ranked_p[i] * m / (i + 1))
        q[i] = val
        prev = val
    out = np.empty(m, dtype=np.float64)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def matched_pairs_test(
    r_true: np.ndarray,
    r_pred: np.ndarray,
    C: np.ndarray,
    max_comp_dist: float = 0.15,
    min_tf_gap_std: float = 1.0,
) -> dict[str, float]:
    """Matched-Pairs Test: patient pairs with nearly identical estimated composition
    ||c_i - c_j|| <= max_comp_dist but divergent true TF score |r_i - r_j| >= min_tf_gap_std * sd."""
    N = len(r_true)
    C_std = (C - C.mean(axis=0, keepdims=True)) / np.maximum(C.std(axis=0, keepdims=True), 1e-6)
    tf_gap_thresh = min_tf_gap_std * float(r_true.std())
    true_diffs, pred_diffs = [], []
    for i in range(N):
        dists = np.linalg.norm(C_std[i + 1 :] - C_std[i], axis=1) / np.sqrt(max(1, C.shape[1]))
        close = np.where(dists <= max_comp_dist)[0] + (i + 1)
        for j in close:
            dt = float(r_true[i] - r_true[j])
            if abs(dt) >= tf_gap_thresh:
                true_diffs.append(dt)
                pred_diffs.append(float(r_pred[i] - r_pred[j]))
    if len(true_diffs) < 10:
        return {"n_pairs": len(true_diffs), "sign_concordance": float("nan"), "diff_corr": float("nan")}
    td = np.array(true_diffs)
    pd = np.array(pred_diffs)
    return {
        "n_pairs": len(true_diffs),
        "sign_concordance": float(np.mean(np.sign(td) == np.sign(pd))),
        "diff_corr": pearson_r_np(td, pd),
    }


def _bootstrap_corr_ci(y: np.ndarray, yhat: np.ndarray, n_boot: int = 500, seed: int = 42) -> tuple[float, float, float]:
    r = pearson_r_np(y, yhat)
    if len(y) < 10 or np.isnan(r):
        return r, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=np.float64)
    n = len(y)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals[b] = pearson_r_np(y[idx], yhat[idx])
    return r, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def evaluate_composition_disentanglement(
    R_true: np.ndarray,
    R_pred_oof: np.ndarray,
    C_comp: np.ndarray,
    folds: np.ndarray,
    tss_codes: np.ndarray,
    tf_names: list[str],
    y_class: np.ndarray | None = None,
    use_gbdt: bool = True,
    r_gate: float = 0.30,
    n_boot: int = 1000,
    seed: int = 42,
    R_pred_nested_tr_by_fold: dict[int, np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Run strictly out-of-fold Ridge AND nonlinear GBDT Delta R^2, residual R^2,
    within-class correlations (MSI-H vs MSS), matched-pairs, and site-block bootstrap."""
    N, K = R_true.shape
    uniq_folds = np.unique(folds)
    rng = np.random.default_rng(seed)

    has_sklearn = False
    if use_gbdt:
        try:
            import sklearn.ensemble  # noqa: F401

            has_sklearn = True
        except ImportError:
            has_sklearn = False

    tss_to_idx: dict[str, np.ndarray] = {str(code): np.where(tss_codes == code)[0] for code in np.unique(tss_codes)}
    tss_keys = list(tss_to_idx.keys())

    def _eval_one_tf(k: int) -> tuple[dict[str, Any], float, float]:
        rng_k = np.random.default_rng(seed + 10007 * (k + 1))
        y = R_true[:, k].astype(np.float64)
        yhat = R_pred_oof[:, k].astype(np.float64)

        null_ridge_oof = np.zeros(N, dtype=np.float64)
        joint_ridge_oof = np.zeros(N, dtype=np.float64)
        res_true_oof = np.zeros(N, dtype=np.float64)
        res_pred_oof = np.zeros(N, dtype=np.float64)

        null_gbdt_oof = np.zeros(N, dtype=np.float64)
        joint_gbdt_oof = np.zeros(N, dtype=np.float64)

        for vf in uniq_folds:
            tr = folds != vf
            va = folds == vf

            # Linear Ridge composition null & joint model (strictly nested inner-CV r_hat on tr when provided!)
            yhat_tr = (
                R_pred_nested_tr_by_fold[int(vf)][:, k].astype(np.float64)
                if R_pred_nested_tr_by_fold is not None and int(vf) in R_pred_nested_tr_by_fold
                else yhat[tr]
            )
            w_m, b_m, mx_m, sx_m = fit_ridge_cv(C_comp[tr], y[tr], folds[tr])
            null_ridge_oof[va] = predict_ridge(C_comp[va], w_m, b_m, mx_m, sx_m)

            X_joint_tr = np.column_stack([yhat_tr, C_comp[tr]])
            X_joint_va = np.column_stack([yhat[va], C_comp[va]])
            w_g, b_g, mx_g, sx_g = fit_ridge_cv(X_joint_tr, y[tr], folds[tr])
            joint_ridge_oof[va] = predict_ridge(X_joint_va, w_g, b_g, mx_g, sx_g)

            w_h, b_h, mx_h, sx_h = fit_ridge_cv(C_comp[tr], yhat_tr, folds[tr])
            res_true_oof[va] = y[va] - null_ridge_oof[va]
            res_pred_oof[va] = yhat[va] - predict_ridge(C_comp[va], w_h, b_h, mx_h, sx_h)

            # Nonlinear GBDT composition null & joint model
            if has_sklearn:
                null_gbdt_oof[va] = fit_predict_gbdt_cv(C_comp[tr], y[tr], folds[tr], C_comp[va], seed=seed + k)
                joint_gbdt_oof[va] = fit_predict_gbdt_cv(X_joint_tr, y[tr], folds[tr], X_joint_va, seed=seed + k)

        r_oof = pearson_r_np(y, yhat)
        r2_null_r = r2_score_np(y, null_ridge_oof)
        r2_joint_r = r2_score_np(y, joint_ridge_oof)
        delta_r2_r = r2_joint_r - r2_null_r
        delta_r2_r_clip = max(0.0, r2_joint_r) - max(0.0, r2_null_r)
        r2_res = r2_score_np(res_true_oof, res_pred_oof)
        r_partial = pearson_r_np(res_true_oof, res_pred_oof)

        if has_sklearn:
            r2_null_g = r2_score_np(y, null_gbdt_oof)
            r2_joint_g = r2_score_np(y, joint_gbdt_oof)
            delta_r2_g = r2_joint_g - r2_null_g
            delta_r2_g_clip = max(0.0, r2_joint_g) - max(0.0, r2_null_g)
        else:
            r2_null_g = r2_joint_g = delta_r2_g = delta_r2_g_clip = float("nan")

        # Site-stratified block-bootstrap (n_boot resamples)
        boot_r = np.empty(n_boot, dtype=np.float64)
        boot_dr2_r = np.empty(n_boot, dtype=np.float64)
        boot_dr2_r_clip = np.empty(n_boot, dtype=np.float64)
        boot_dr2_g = np.empty(n_boot, dtype=np.float64) if has_sklearn else None
        boot_dr2_g_clip = np.empty(n_boot, dtype=np.float64) if has_sklearn else None
        for b in range(n_boot):
            sampled_sites = rng_k.choice(tss_keys, size=len(tss_keys), replace=True)
            b_idx = np.concatenate([tss_to_idx[s] for s in sampled_sites])
            boot_r[b] = pearson_r_np(y[b_idx], yhat[b_idx])
            r2j_b = r2_score_np(y[b_idx], joint_ridge_oof[b_idx])
            r2n_b = r2_score_np(y[b_idx], null_ridge_oof[b_idx])
            boot_dr2_r[b] = r2j_b - r2n_b
            boot_dr2_r_clip[b] = max(0.0, r2j_b) - max(0.0, r2n_b)
            if has_sklearn and boot_dr2_g is not None and boot_dr2_g_clip is not None:
                r2jg_b = r2_score_np(y[b_idx], joint_gbdt_oof[b_idx])
                r2ng_b = r2_score_np(y[b_idx], null_gbdt_oof[b_idx])
                boot_dr2_g[b] = r2jg_b - r2ng_b
                boot_dr2_g_clip[b] = max(0.0, r2jg_b) - max(0.0, r2ng_b)

        r_ci_lo, r_ci_hi = float(np.percentile(boot_r, 2.5)), float(np.percentile(boot_r, 97.5))
        dr2_r_lo, dr2_r_hi = float(np.percentile(boot_dr2_r, 2.5)), float(np.percentile(boot_dr2_r, 97.5))
        dr2_rc_lo, dr2_rc_hi = float(np.percentile(boot_dr2_r_clip, 2.5)), float(np.percentile(boot_dr2_r_clip, 97.5))
        pval_r = float((np.sum(boot_dr2_r <= 0.0) + 1.0) / (n_boot + 1.0))

        if has_sklearn and boot_dr2_g is not None and boot_dr2_g_clip is not None:
            dr2_g_lo, dr2_g_hi = float(np.percentile(boot_dr2_g, 2.5)), float(np.percentile(boot_dr2_g, 97.5))
            dr2_gc_lo, dr2_gc_hi = float(np.percentile(boot_dr2_g_clip, 2.5)), float(np.percentile(boot_dr2_g_clip, 97.5))
            pval_g = float((np.sum(boot_dr2_g <= 0.0) + 1.0) / (n_boot + 1.0))
        else:
            dr2_g_lo = dr2_g_hi = dr2_gc_lo = dr2_gc_hi = pval_g = float("nan")

        wc = {}
        if y_class is not None:
            for cls_val, cls_name in [(1, "pos"), (0, "neg")]:
                m = y_class == cls_val
                rc, rlo, rhi = _bootstrap_corr_ci(y[m], yhat[m], n_boot=400, seed=seed + k)
                wc[f"r_within_{cls_name}"] = round(rc, 4) if not np.isnan(rc) else None
                wc[f"r_within_{cls_name}_ci"] = [round(rlo, 4), round(rhi, 4)] if not np.isnan(rlo) else None

        mp = matched_pairs_test(y, yhat, C_comp)
        row: dict[str, Any] = {
            "tf": tf_names[k],
            "r_oof": round(r_oof, 4),
            "r_ci_lo": round(r_ci_lo, 4),
            "r_ci_hi": round(r_ci_hi, 4),
            "r_partial": round(r_partial, 4),
            "passes_r_gate": bool(r_oof > r_gate and r_ci_lo > 0.0),
            "r2_comp_null_ridge": round(r2_null_r, 4),
            "r2_joint_ridge": round(r2_joint_r, 4),
            "delta_r2_ridge": round(delta_r2_r, 4),
            "delta_r2_ridge_clipped": round(delta_r2_r_clip, 4),
            "delta_r2_ridge_ci": [round(dr2_r_lo, 4), round(dr2_r_hi, 4)],
            "delta_r2_ridge_clipped_ci": [round(dr2_rc_lo, 4), round(dr2_rc_hi, 4)],
            "pval_ridge": round(pval_r, 5),
            "r2_comp_null_gbdt": round(r2_null_g, 4) if not np.isnan(r2_null_g) else None,
            "r2_joint_gbdt": round(r2_joint_g, 4) if not np.isnan(r2_joint_g) else None,
            "delta_r2_gbdt": round(delta_r2_g, 4) if not np.isnan(delta_r2_g) else None,
            "delta_r2_gbdt_clipped": round(delta_r2_g_clip, 4) if not np.isnan(delta_r2_g_clip) else None,
            "delta_r2_gbdt_ci": [round(dr2_g_lo, 4), round(dr2_g_hi, 4)] if not np.isnan(dr2_g_lo) else None,
            "delta_r2_gbdt_clipped_ci": [round(dr2_gc_lo, 4), round(dr2_gc_hi, 4)] if not np.isnan(dr2_gc_lo) else None,
            "pval_gbdt": round(pval_g, 5) if not np.isnan(pval_g) else None,
            "r2_res": round(r2_res, 4),
            "matched_n_pairs": mp["n_pairs"],
            "matched_sign_conc": round(mp["sign_concordance"], 4) if not np.isnan(mp["sign_concordance"]) else None,
            **wc,
        }
        return row, pval_r, pval_g

    try:
        from joblib import Parallel, delayed
        res_list = Parallel(n_jobs=-1, prefer="processes")(delayed(_eval_one_tf)(k) for k in range(K))
    except Exception:
        res_list = [_eval_one_tf(k) for k in range(K)]

    rows: list[dict[str, Any]] = [r for r, _, _ in res_list]
    pvals_ridge = np.array([pr for _, pr, _ in res_list], dtype=np.float64)
    pvals_gbdt = np.array([pg if not np.isnan(pg) else 1.0 for _, _, pg in res_list], dtype=np.float64)

    q_ridge = benjamini_hochberg(pvals_ridge)
    q_gbdt = benjamini_hochberg(pvals_gbdt) if has_sklearn else np.ones(K)
    for k in range(K):
        rows[k]["qval_bh_ridge"] = round(float(q_ridge[k]), 5)
        rows[k]["sig_beyond_comp_ridge"] = bool(q_ridge[k] < 0.05 and rows[k]["delta_r2_ridge"] > 0.0)
        if has_sklearn:
            rows[k]["qval_bh_gbdt"] = round(float(q_gbdt[k]), 5)
            rows[k]["sig_beyond_comp_gbdt"] = bool(q_gbdt[k] < 0.05 and (rows[k]["delta_r2_gbdt"] or 0.0) > 0.0)

    rows.sort(key=lambda d: -d["delta_r2_ridge"])
    return rows


def evaluate_external_regulon_transfer(
    R_true_ext: np.ndarray,
    R_pred_ext: np.ndarray,
    tf_names: list[str],
    y_ext: np.ndarray | None = None,
    preservation: np.ndarray | None = None,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Zero-shot external regulon evaluation (CPTAC-2), overall, within-class, and stratified FFPE vs frozen."""
    K = R_true_ext.shape[1]
    per_tf = []
    for k in range(K):
        r, lo, hi = _bootstrap_corr_ci(R_true_ext[:, k], R_pred_ext[:, k], n_boot=n_boot, seed=seed + k)
        entry: dict[str, Any] = {"tf": tf_names[k], "r_ext": round(r, 4), "r_ext_ci": [round(lo, 4), round(hi, 4)]}
        if y_ext is not None:
            for c_val, cname in [(1, "pos"), (0, "neg")]:
                m = y_ext == c_val
                rc, _, _ = _bootstrap_corr_ci(R_true_ext[m, k], R_pred_ext[m, k], n_boot=200, seed=seed + k)
                entry[f"r_within_{cname}"] = round(rc, 4) if not np.isnan(rc) else None
        per_tf.append(entry)

    strat: dict[str, float] = {}
    if preservation is not None:
        for ptype in np.unique(preservation):
            m = preservation == ptype
            if m.sum() >= 10:
                rs = [pearson_r_np(R_true_ext[m, k], R_pred_ext[m, k]) for k in range(K)]
                strat[str(ptype)] = round(float(np.nanmedian(rs)), 4)

    return {
        "median_r_ext": round(float(np.nanmedian([d["r_ext"] for d in per_tf])), 4),
        "n_tfs_ci_above_zero": int(sum(1 for d in per_tf if d["r_ext_ci"][0] > 0.0)),
        "stratified_median_r": strat,
        "per_tf": sorted(per_tf, key=lambda d: -d["r_ext"]),
    }
