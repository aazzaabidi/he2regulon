"""Stage 3: Label-Conditioned and Counterfactually Calibrated Post-Hoc Auditing (MLWA Specs).

Implements:
  - Global intra-center meta-analyzed Regulon Coherence rho_audit = corr(delta_pred, delta_true)
  - Label-conditioned within-class regulon alignment:
        rho_cond,k^(y) = corr(r_{i,k}, s_i | y_i = y, site, c_i)
    estimated separately within MSI-H (y=1) and MSS (y=0) with 95% bootstrap CIs
  - Paired counterfactual shortcut intervention evaluation (introduce / remove / reverse)
  - Matched-AUROC comparator evaluation (clean vs. shortcut-reliant classifiers at similar AUROC)
  - Error dissection margin m_i separating visual errors (m_i > 0) vs. molecularly discordant cases (m_i <= 0)
    (strictly avoiding unsupported 'mislabeled' claims without independent pathology adjudication).
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _residualize(Y: np.ndarray, X: np.ndarray) -> np.ndarray:
    A = np.column_stack([np.ones(len(Y)), X])
    beta, *_ = np.linalg.lstsq(A, Y, rcond=None)
    return Y - A @ beta


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return 0.0
    ac = a - a.mean()
    bc = b - b.mean()
    denom = float(np.linalg.norm(ac) * np.linalg.norm(bc))
    return float(np.dot(ac, bc) / denom) if denom > 1e-12 else 0.0


def _build_site_comp_covariates(tss_codes: np.ndarray, C_comp: np.ndarray | None) -> np.ndarray:
    uniq_sites = list(np.unique(tss_codes))
    parts = []
    if len(uniq_sites) > 1:
        oh = np.zeros((len(tss_codes), len(uniq_sites) - 1), dtype=np.float64)
        for j, s in enumerate(uniq_sites[1:]):
            oh[:, j] = (tss_codes == s).astype(np.float64)
        parts.append(oh)
    if C_comp is not None and C_comp.size > 0:
        parts.append(C_comp.astype(np.float64))
    if not parts:
        return np.zeros((len(tss_codes), 0), dtype=np.float64)
    return np.column_stack(parts)


def intra_center_meta_signature(
    R: np.ndarray,
    target: np.ndarray,
    tss_codes: np.ndarray,
    C_comp: np.ndarray | None = None,
    min_center_n: int = 8,
) -> np.ndarray:
    """Compute covariate-adjusted association signature across K regulons WITHIN each hospital TSS
    and combine centers via inverse-variance (n_c - 3) weighted Fisher-z meta-analysis."""
    N, K = R.shape
    R_adj = _residualize(R, C_comp) if C_comp is not None else R.copy()
    t_adj = _residualize(target.reshape(-1, 1), C_comp).ravel() if C_comp is not None else target.astype(np.float64)

    uniq_sites = np.unique(tss_codes)
    num = np.zeros(K, dtype=np.float64)
    den = np.zeros(K, dtype=np.float64)
    used_sites = 0

    for site in uniq_sites:
        idx = np.where(tss_codes == site)[0]
        if len(idx) < min_center_n:
            continue
        ts = t_adj[idx]
        if ts.std() < 1e-8:
            continue
        used_sites += 1
        w = max(1.0, float(len(idx) - 3))
        Rs = R_adj[idx]
        tsc = ts - ts.mean()
        t_norm = float(np.linalg.norm(tsc))
        Rsc = Rs - Rs.mean(axis=0, keepdims=True)
        r_norms = np.maximum(np.linalg.norm(Rsc, axis=0), 1e-12)
        r_site = np.clip((tsc @ Rsc) / (t_norm * r_norms), -0.99, 0.99)
        z_site = np.arctanh(r_site)
        num += w * z_site
        den += w

    if used_sites == 0:
        cov = _build_site_comp_covariates(tss_codes, C_comp)
        Ra = _residualize(R, cov) if cov.shape[1] > 0 else R
        ta = _residualize(target.reshape(-1, 1), cov).ravel() if cov.shape[1] > 0 else target.astype(np.float64)
        tc = ta - ta.mean()
        Rsc = Ra - Ra.mean(axis=0, keepdims=True)
        return (tc @ Rsc) / np.maximum(np.linalg.norm(tc) * np.linalg.norm(Rsc, axis=0), 1e-12)

    return np.tanh(num / np.maximum(den, 1e-12))


def _bc_bootstrap_ci(est: float, boot_vals: np.ndarray, alpha: float = 0.05) -> list[float]:
    """Fisher-z bias-corrected percentile bootstrap CI.
    Corrects finite-sample correlation attenuation from resampling with replacement while
    preserving exact bootstrap dispersion and bounding the CI strictly inside (-1, +1)."""
    z_est = float(np.arctanh(np.clip(est, -0.999, 0.999)))
    z_boot = np.arctanh(np.clip(boot_vals, -0.999, 0.999))
    z_bias = float(np.median(z_boot) - z_est)
    z_deb = z_boot - z_bias
    lo = float(np.tanh(np.percentile(z_deb, 100.0 * alpha / 2.0)))
    hi = float(np.tanh(np.percentile(z_deb, 100.0 * (1.0 - alpha / 2.0))))
    return [round(lo, 4), round(hi, 4)]


def compute_label_conditioned_alignment(
    R_audit: np.ndarray,
    y_true: np.ndarray,
    s_pred_logit: np.ndarray,
    tss_codes: np.ndarray,
    delta_true_ref: np.ndarray,
    C_comp: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute label-conditioned within-class regulon alignment:
        rho_cond,k^(y) = corr(r_{i,k}, s_i | y_i = y, site, c_i)
    separately for y=1 (MSI-H) and y=0 (MSS), plus Pearson alignment of rho_cond^(y)
    against the ground-truth biological signature delta_true_ref (with bias-corrected 95% CIs)."""
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {}

    for cls_val, cls_name in [(1, "pos_class"), (0, "neg_class")]:
        m = y_true == cls_val
        n_c = int(m.sum())
        if n_c < 12:
            out[cls_name] = {"n": n_c, "alignment": float("nan"), "ci_95": [float("nan"), float("nan")]}
            continue

        Rc = R_audit[m].astype(np.float64)
        sc = s_pred_logit[m].astype(np.float64)
        cov_c = _build_site_comp_covariates(tss_codes[m], C_comp[m] if C_comp is not None else None)
        Ra = _residualize(Rc, cov_c) if cov_c.shape[1] > 0 else Rc
        sa = _residualize(sc.reshape(-1, 1), cov_c).ravel() if cov_c.shape[1] > 0 else sc

        def _vec_corr(Rm: np.ndarray, sv: np.ndarray) -> np.ndarray:
            svc = sv - sv.mean()
            Rmc = Rm - Rm.mean(axis=0, keepdims=True)
            denom = np.maximum(np.linalg.norm(svc) * np.linalg.norm(Rmc, axis=0), 1e-12)
            return (svc @ Rmc) / denom

        rho_vec = _vec_corr(Ra, sa)
        align = _pearson(rho_vec, delta_true_ref)

        boot_vals = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            idx = rng.integers(0, n_c, size=n_c)
            boot_vals[b] = _pearson(_vec_corr(Ra[idx], sa[idx]), delta_true_ref)

        out[cls_name] = {
            "n": n_c,
            "alignment": round(align, 4),
            "ci_95": _bc_bootstrap_ci(align, boot_vals, alpha=0.05),
            "mean_abs_rho_cond": round(float(np.mean(np.abs(rho_vec))), 4),
            "per_tf_rho_cond": rho_vec,
        }
    return out


def compute_audit_coherence(
    R_audit: np.ndarray,
    y_true: np.ndarray,
    s_pred_logit: np.ndarray,
    tss_codes: np.ndarray,
    C_comp: np.ndarray | None = None,
    n_perm: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute global intra-center meta-analyzed rho_audit + permutation null p-value
    AND label-conditioned within-class alignment rho_cond^(y) (MSI-H and MSS separately)."""
    delta_true = intra_center_meta_signature(R_audit, y_true.astype(np.float64), tss_codes, C_comp)
    delta_pred = intra_center_meta_signature(R_audit, s_pred_logit.astype(np.float64), tss_codes, C_comp)
    rho = _pearson(delta_pred, delta_true)

    rng = np.random.default_rng(seed)
    null_rhos = np.empty(n_perm, dtype=np.float64)
    for b in range(n_perm):
        y_perm = y_true.copy()
        for site in np.unique(tss_codes):
            idx = np.where(tss_codes == site)[0]
            y_perm[idx] = rng.permutation(y_perm[idx])
        dt_perm = intra_center_meta_signature(R_audit, y_perm.astype(np.float64), tss_codes, C_comp)
        null_rhos[b] = _pearson(delta_pred, dt_perm)

    pval = float((np.sum(null_rhos >= rho) + 1.0) / (n_perm + 1.0))
    cond = compute_label_conditioned_alignment(
        R_audit, y_true, s_pred_logit, tss_codes, delta_true, C_comp=C_comp, seed=seed
    )
    return {
        "rho_audit": round(rho, 4),
        "perm_null_mean": round(float(null_rhos.mean()), 4),
        "perm_null_p95": round(float(np.percentile(null_rhos, 95)), 4),
        "pval": round(pval, 5),
        "label_conditioned": {
            k: {kk: vv for kk, vv in v.items() if kk != "per_tf_rho_cond"} for k, v in cond.items()
        },
        "delta_true": delta_true,
        "delta_pred": delta_pred,
    }


def evaluate_counterfactual_shortcut_audit(
    R_audit: np.ndarray,
    y_true: np.ndarray,
    tss_codes: np.ndarray,
    logits_by_regime: dict[str, np.ndarray],
    C_comp: np.ndarray | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare global rho_audit and label-conditioned rho_cond across paired counterfactual
    regimes (e.g., 'clean', 'shortcut_introduced', 'shortcut_removed', 'shortcut_reversed',
    'matched_auroc_confounded', 'tss_only', 'rna_oracle')."""
    summary: dict[str, Any] = {}
    for name, logits in logits_by_regime.items():
        res = compute_audit_coherence(R_audit, y_true, logits, tss_codes, C_comp=C_comp, n_perm=300, seed=seed)
        summary[name] = {
            "rho_audit": res["rho_audit"],
            "pval": res["pval"],
            "rho_cond_pos": res["label_conditioned"]["pos_class"],
            "rho_cond_neg": res["label_conditioned"]["neg_class"],
        }
    return summary


def dissect_errors_molecular_discordance(
    R_train: np.ndarray,
    y_train: np.ndarray,
    R_audit: np.ndarray,
    y_audit: np.ndarray,
    y_pred_bin: np.ndarray,
) -> dict[str, Any]:
    """Compute RNA-centroid cosine margin m_i for every misclassified audit patient:
      m_i = (2*y_i - 1) * (cos(r_i, mu_1) - cos(r_i, mu_0))
    Separates visual errors (m_i > 0) vs. molecularly discordant cases (m_i <= 0)."""
    mu0 = R_train[y_train == 0].mean(axis=0)
    mu1 = R_train[y_train == 1].mean(axis=0)
    mu0 = mu0 / max(float(np.linalg.norm(mu0)), 1e-12)
    mu1 = mu1 / max(float(np.linalg.norm(mu1)), 1e-12)

    norms = np.maximum(np.linalg.norm(R_audit, axis=1, keepdims=True), 1e-12)
    Rn = R_audit / norms
    margins = (2.0 * y_audit - 1.0) * (Rn @ mu1 - Rn @ mu0)

    err_mask = y_pred_bin != y_audit
    err_margins = margins[err_mask]
    n_err = int(err_mask.sum())
    n_visual = int((err_margins > 0).sum())
    n_discordant = int((err_margins <= 0).sum())
    return {
        "n_errors": n_err,
        "n_visual_errors": n_visual,
        "n_molecularly_discordant": n_discordant,
        "pct_molecularly_discordant": round(100.0 * n_discordant / max(1, n_err), 1),
        "margins_all": margins,
    }


# Backward-compatible alias
dissect_errors_biological_margin = dissect_errors_molecular_discordance
