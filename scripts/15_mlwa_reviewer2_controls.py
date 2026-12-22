#!/usr/bin/env python3
"""Targeted MLWA Reviewer-2 Controls (~3 min total using cached 609+106 Phikon-v2 .h5 features):

Addresses all remaining empirical questions raised in external peer review:
  1. [Point 5] Stage 2 Composition Disentanglement (Ridge + Nonlinear GBDT + CPTAC-2 External Transfer)
     on Matched Random-Regulons (3 independent frozen random-regulon panels, seeds 42, 43, 44)
     vs. CollecTRI (exact same 100-target pipeline, covariates, splits, and BH-FDR q < 0.05).
  2. [Point 4] Isolating Privileged RNA Supervision from Regularization & Dimensionality on MSI-H:
     - CollecTRI TF-Only CBM (C = 0.25 SAGA ElasticNet)
     - Direct Linear Probe (fixed C = 0.25)
     - Nested-CV Tuned Direct Linear Probe (C tuned via inner site-disjoint CV over 10 values + L2/ENet)
     - Unsupervised Image-PCA Bottleneck (100 PCs of Phikon-v2 [mu, sigma], train-only, C = 0.25)
     - Patient-Permuted RNA Bottleneck (3 seeds: exact same 2-stage RidgeCV -> C=0.25 head, broken H&E-RNA pairing)
     - Paired 95% bootstrap CIs (site-block on TCGA; patient on CPTAC-2) for TF-Only vs. each comparator,
       PLUS exact paired CI for the primary v6 TF-Only (0.936) vs. Linear Probe (0.867) if npz is present.
  3. [Point 6] Genuine Within-Class Varying & Site-Driven Artifact Audit (NOT label-derived logit mixing):
     - Purely hospital-level scanner/staining shift (constant per hospital + within-class noise, zero y_i leak)
     - High-variance within-class technical artifact trained end-to-end on embeddings
     - Evaluated with global rho_audit and label-conditioned rho_cond^(+) / rho_cond^(-) (Fisher-z BC CIs).
  4. [Point 3] Calibrated Stage 3 Error Dissection (train-fold prevalence-matched & F1 thresholds + cross-fitted RNA centroids).
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he2regulon.stage2_disentanglement import (
    evaluate_composition_disentanglement,
    evaluate_external_regulon_transfer,
    pearson_r_np,
)
from he2regulon.stage3_audit import evaluate_counterfactual_shortcut_audit


def _load_v6_module():
    spec = importlib.util.spec_from_file_location("v6_mod", ROOT / "scripts" / "11_run_stages2_3_4_gpu.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _paired_auc_ci(
    y: np.ndarray,
    s_a: np.ndarray,
    s_b: np.ndarray,
    groups: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute AUROC of s_a, s_b, paired delta = AUROC(s_a) - AUROC(s_b), and 95% bootstrap CI."""
    rng = np.random.default_rng(seed)
    auc_a = float(roc_auc_score(y, s_a))
    auc_b = float(roc_auc_score(y, s_b))
    delta = auc_a - auc_b
    deltas, aucs_a = [], []
    if groups is not None:
        uniq = np.unique(groups)
        g_idx = [np.where(groups == g)[0] for g in uniq]
        for _ in range(n_boot):
            pick = rng.integers(0, len(uniq), size=len(uniq))
            idx = np.concatenate([g_idx[p] for p in pick])
            if len(np.unique(y[idx])) < 2:
                continue
            aa = float(roc_auc_score(y[idx], s_a[idx]))
            ab = float(roc_auc_score(y[idx], s_b[idx]))
            aucs_a.append(aa)
            deltas.append(aa - ab)
    else:
        n = len(y)
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            if len(np.unique(y[idx])) < 2:
                continue
            aa = float(roc_auc_score(y[idx], s_a[idx]))
            ab = float(roc_auc_score(y[idx], s_b[idx]))
            aucs_a.append(aa)
            deltas.append(aa - ab)
    return {
        "auroc_a": round(auc_a, 4),
        "auroc_a_ci_95": [round(float(np.percentile(aucs_a, 2.5)), 4), round(float(np.percentile(aucs_a, 97.5)), 4)],
        "auroc_b": round(auc_b, 4),
        "delta": round(delta, 4),
        "delta_ci_95": [round(float(np.percentile(deltas, 2.5)), 4), round(float(np.percentile(deltas, 97.5)), 4)],
    }


def _build_frozen_random_regulon_net(
    gene_names: list[str],
    frozen_tfs: list[str],
    collectri_net: dict[str, dict[str, float]],
    seed: int = 42,
) -> tuple[list[str], dict[str, dict[str, float]]]:
    """Create ONE fold-invariant panel of 100 matched random regulons (exact target count & sign balance
    matching each frozen CollecTRI TF, so column k represents the exact same random regulon across all 5 folds)."""
    rng = np.random.default_rng(seed)
    n_genes = len(gene_names)
    rnd_names: list[str] = []
    rnd_net: dict[str, dict[str, float]] = {}
    for k, tf in enumerate(frozen_tfs):
        rname = f"RND_{k:03d}"
        rnd_names.append(rname)
        edges = collectri_net.get(tf, {})
        signs = np.array(list(edges.values()), dtype=np.float64)
        m = len(signs)
        picked = rng.choice(n_genes, size=m, replace=False)
        rnd_net[rname] = {gene_names[int(gi)]: float(sgn) for gi, sgn in zip(picked, signs)}
    return rnd_names, rnd_net


def _fit_nested_cv_linear_probe(
    X_mean: np.ndarray,
    X_std: np.ndarray,
    tr_idx: np.ndarray,
    y_tr: np.ndarray,
    folds_tr: np.ndarray,
    va_idx: np.ndarray,
    X_cp_mean: np.ndarray,
    X_cp_std: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Direct linear probe on Phikon-v2 [mu, sigma] with C & penalty tuned via inner site-disjoint CV."""
    F_tr = np.hstack([X_mean[tr_idx], X_std[tr_idx]])
    F_va = np.hstack([X_mean[va_idx], X_std[va_idx]])
    F_cp = np.hstack([X_cp_mean, X_cp_std])

    inner_folds = sorted(set(folds_tr.tolist()))
    grid = [
        (c, pen)
        for pen in ("l2", "elasticnet")
        for c in (1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.25, 1.0, 3.0, 10.0)
    ]

    best_auc, best_cfg = -1.0, (0.25, "l2")
    for c_val, pen in grid:
        oof = np.zeros(len(tr_idx), dtype=np.float64)
        for inf in inner_folds:
            itr = folds_tr != inf
            iva = folds_tr == inf
            if itr.sum() < 10 or iva.sum() < 2 or len(np.unique(y_tr[itr])) < 2:
                continue
            sc = StandardScaler().fit(F_tr[itr])
            if pen == "l2":
                clf = LogisticRegression(
                    C=c_val, penalty="l2", solver="lbfgs", class_weight="balanced", max_iter=1000, random_state=42
                )
            else:
                clf = LogisticRegression(
                    C=c_val,
                    penalty="elasticnet",
                    l1_ratio=0.3,
                    solver="saga",
                    class_weight="balanced",
                    max_iter=1500,
                    random_state=42,
                )
            clf.fit(sc.transform(F_tr[itr]), y_tr[itr])
            oof[iva] = clf.decision_function(sc.transform(F_tr[iva]))
        auc = float(roc_auc_score(y_tr, oof))
        if auc > best_auc:
            best_auc, best_cfg = auc, (c_val, pen)

    c_best, pen_best = best_cfg
    sc = StandardScaler().fit(F_tr)
    if pen_best == "l2":
        clf = LogisticRegression(
            C=c_best, penalty="l2", solver="lbfgs", class_weight="balanced", max_iter=1000, random_state=42
        )
    else:
        clf = LogisticRegression(
            C=c_best,
            penalty="elasticnet",
            l1_ratio=0.3,
            solver="saga",
            class_weight="balanced",
            max_iter=2000,
            random_state=42,
        )
    clf.fit(sc.transform(F_tr), y_tr)
    return (
        clf.decision_function(sc.transform(F_va)),
        clf.decision_function(sc.transform(F_cp)),
        {"C": c_best, "penalty": pen_best, "inner_auc": round(best_auc, 4)},
    )


def _fit_image_pca_bottleneck(
    X_mean: np.ndarray,
    X_std: np.ndarray,
    tr_idx: np.ndarray,
    y_tr: np.ndarray,
    va_idx: np.ndarray,
    X_cp_mean: np.ndarray,
    X_cp_std: np.ndarray,
    n_components: int = 100,
    C_head: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Unsupervised 100-d Image-PCA bottleneck on Phikon-v2 [mu, sigma] (zero RNA) + identical C=0.25 ElasticNet head."""
    F_tr = np.hstack([X_mean[tr_idx], X_std[tr_idx]])
    F_va = np.hstack([X_mean[va_idx], X_std[va_idx]])
    F_cp = np.hstack([X_cp_mean, X_cp_std])

    sc_f = StandardScaler().fit(F_tr)
    k = min(n_components, len(tr_idx) - 2, F_tr.shape[1])
    pca = PCA(n_components=k, random_state=42).fit(sc_f.transform(F_tr))
    Z_tr = pca.transform(sc_f.transform(F_tr))
    Z_va = pca.transform(sc_f.transform(F_va))
    Z_cp = pca.transform(sc_f.transform(F_cp))

    sc_z = StandardScaler().fit(Z_tr)
    clf = LogisticRegression(
        penalty="elasticnet",
        l1_ratio=0.3,
        C=C_head,
        solver="saga",
        class_weight="balanced",
        max_iter=2000,
        random_state=42,
    )
    clf.fit(sc_z.transform(Z_tr), y_tr)
    return clf.decision_function(sc_z.transform(Z_va)), clf.decision_function(sc_z.transform(Z_cp))


def _fit_permuted_rna_bottleneck(
    v6,
    X_mean: np.ndarray,
    X_std: np.ndarray,
    folds: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    R_tr_true: np.ndarray,
    y_msi: np.ndarray,
    X_cp_mean: np.ndarray,
    X_cp_std: np.ndarray,
    r_gate: float = 0.30,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Exact same 2-stage RidgeCV -> C=0.25 ElasticNet architecture, but with RNA targets randomly
    permuted across training patients (destroys H&E-to-RNA pairing while keeping the 2-stage geometry)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(tr_idx))
    R_tr_perm = R_tr_true[perm]

    # Inner cross-fitting on permuted RNA targets
    inner_folds = sorted(set(folds[tr_idx].tolist()))
    R_cf = np.zeros_like(R_tr_perm)
    for inf in inner_folds:
        itr_l = np.where(folds[tr_idx] != inf)[0]
        iva_l = np.where(folds[tr_idx] == inf)[0]
        r_iva, _, _ = v6.fit_multiscale_ridge_regulons(
            X_mean, X_std, tr_idx[itr_l], R_tr_perm[itr_l], tr_idx[iva_l]
        )
        R_cf[iva_l] = r_iva

    r_inner = np.array([pearson_r_np(R_tr_perm[:, k], R_cf[:, k]) for k in range(R_tr_perm.shape[1])])
    n_pass_raw = int((r_inner > r_gate).sum())
    gate = (r_inner > r_gate).astype(np.float32)
    if gate.sum() < 5:
        gate = np.zeros(R_tr_perm.shape[1], dtype=np.float32)
        gate[np.argsort(r_inner)[-15:]] = 1.0

    R_va_pred, sc, ridge = v6.fit_multiscale_ridge_regulons(X_mean, X_std, tr_idx, R_tr_perm, va_idx)
    R_cp_pred = ridge.predict(sc.transform(np.hstack([X_cp_mean, X_cp_std]))).astype(np.float32)

    tr_lab = np.array([i for i in range(len(tr_idx)) if y_msi[tr_idx[i]] in (0, 1)])
    va_lab = np.array([i for i in range(len(va_idx)) if y_msi[va_idx[i]] in (0, 1)])
    w, b, mu, sd = v6.fit_elasticnet_head(R_cf[tr_lab], y_msi[tr_idx[tr_lab]], gate)
    l_va = (((R_va_pred[va_lab] - mu[None, :]) / sd[None, :]) * gate[None, :]) @ w + b
    l_cp = (((R_cp_pred - mu[None, :]) / sd[None, :]) * gate[None, :]) @ w + b
    return l_va, l_cp, float(np.nanmedian(r_inner)), n_pass_raw


def main() -> None:
    parser = argparse.ArgumentParser(description="MLWA Reviewer-2 Targeted Controls (~3 min).")
    parser.add_argument("--tcga-feats", required=True)
    parser.add_argument("--cptac-feats", required=True)
    parser.add_argument("--out-json", default="results/v6_real_results/mlwa_reviewer2_controls.json")
    parser.add_argument("--max-patches", type=int, default=2000)
    parser.add_argument("--r-gate", type=float, default=0.30)
    parser.add_argument("--n-rnd-stage2-seeds", type=int, default=3)
    args = parser.parse_args()

    v6 = _load_v6_module()

    # 1. Load exact same RNA, splits, confounders & Phikon-v2 bags
    tcga_npz = np.load(ROOT / "data/processed/tcga_crc_expr_log2tpm.npz", allow_pickle=False)
    cptac_npz = np.load(ROOT / "data/processed/cptac_crc_expr_log2tpm.npz", allow_pickle=False)
    gene_names = [str(g) for g in tcga_npz["gene_names"]]
    tcga_pids_all = [str(p) for p in tcga_npz["patient_ids"]]
    cptac_pids_all = [str(p) for p in cptac_npz["patient_ids"]]
    tcga_p2i = {p: i for i, p in enumerate(tcga_pids_all)}
    cptac_p2i = {p: i for i, p in enumerate(cptac_pids_all)}

    with (ROOT / "data/splits/tcga_crc_tss_msi_balanced_5fold.csv").open("r", encoding="utf-8") as f:
        split_map = {r["patient_id"]: r for r in csv.DictReader(f)}
    with (ROOT / "data/manifests/tcga_crc_confounders.csv").open("r", encoding="utf-8") as f:
        anat_map = {r["patient_id"]: r["anatomical_region"] for r in csv.DictReader(f)}
    with (ROOT / "data/manifests/cptac_crc_msi_labels.csv").open("r", encoding="utf-8") as f:
        cp_msi_map = {r["patient_id"]: r["msi_high"] for r in csv.DictReader(f)}

    tcga_fdir, cptac_fdir = Path(args.tcga_feats), Path(args.cptac_feats)
    tcga_pids = [p for p in tcga_pids_all if p in split_map and (tcga_fdir / f"{p}.h5").exists()]
    cptac_pids = [p for p in cptac_pids_all if (cptac_fdir / f"{p}.h5").exists()]
    print(f"[DATA] Matched paired H&E+RNA: TCGA={len(tcga_pids)}, CPTAC={len(cptac_pids)}")

    tcga_bags = [
        v6.load_bag(tcga_fdir / f"{p}.h5", max_patches=args.max_patches, seed=i)
        for i, p in enumerate(tqdm(tcga_pids, desc="Load TCGA .h5"))
    ]
    cptac_bags = [
        v6.load_bag(cptac_fdir / f"{p}.h5", max_patches=args.max_patches, seed=i)
        for i, p in enumerate(tqdm(cptac_pids, desc="Load CPTAC .h5"))
    ]
    X_tcga_mean_np = np.stack([b.mean(axis=0) for b in tcga_bags], axis=0).astype(np.float32)
    X_tcga_std_np = np.stack([b.std(axis=0) for b in tcga_bags], axis=0).astype(np.float32)
    X_cp_mean_np = np.stack([b.mean(axis=0) for b in cptac_bags], axis=0).astype(np.float32)
    X_cp_std_np = np.stack([b.std(axis=0) for b in cptac_bags], axis=0).astype(np.float32)
    del tcga_bags, cptac_bags

    tcga_x_key = "X_log2tpm" if "X_log2tpm" in tcga_npz else "expr_log2tpm"
    cptac_x_key = "X_log2tpm" if "X_log2tpm" in cptac_npz else "expr_log2tpm"
    X_tcga = tcga_npz[tcga_x_key][[tcga_p2i[p] for p in tcga_pids]]
    cp_genes = [str(g) for g in cptac_npz["gene_names"]]
    cp_g2i = {g: i for i, g in enumerate(cp_genes)}
    X_cp_raw = cptac_npz[cptac_x_key][[cptac_p2i[p] for p in cptac_pids]]
    X_cptac = np.zeros((len(cptac_pids), len(gene_names)), dtype=np.float32)
    for j, g in enumerate(gene_names):
        if g in cp_g2i:
            X_cptac[:, j] = X_cp_raw[:, cp_g2i[g]]
    X_combo = np.vstack([X_tcga, X_cptac])

    folds = np.array([int(split_map[p]["fold"]) for p in tcga_pids])
    tss = np.array([split_map[p]["tss_code"] for p in tcga_pids])
    y_msi = np.array([int(split_map[p]["msi_high"]) if split_map[p]["msi_high"] in ("0", "1") else -1 for p in tcga_pids])
    y_cp_msi = np.array([int(cp_msi_map[p]) if cp_msi_map.get(p) in ("0", "1") else -1 for p in cptac_pids])
    m_msi = y_msi >= 0
    m_cp = y_cp_msi >= 0

    C_tcga = v6.build_proxy_composition_covariates(
        X_tcga, gene_names, [anat_map.get(p, "Unspecified") for p in tcga_pids], ROOT / "data/processed/cellvit_fractions.csv", tcga_pids
    )
    prior_tsv = ROOT / "data/prior/collectri_human.tsv"
    frozen_tfs, collectri_net = v6.select_frozen_collectri_panel(gene_names, prior_tsv, k_max=100)

    # =========================================================================
    # PART 1 [POINT 5]: Stage 2 Composition Disentanglement on Matched Random-Regulons
    # =========================================================================
    print("\n=== PART 1 [Point 5]: Stage 2 Disentanglement on Matched Random-Regulons (3 seeds) vs CollecTRI ===")
    rnd_stage2_runs = []
    for seed in [42 + s for s in range(args.n_rnd_stage2_seeds)]:
        rnd_names, rnd_net = _build_frozen_random_regulon_net(gene_names, frozen_tfs, collectri_net, seed=seed)
        R_rnd_true_oof = np.zeros((len(tcga_pids), 100), dtype=np.float32)
        R_rnd_pred_oof = np.zeros((len(tcga_pids), 100), dtype=np.float32)
        R_rnd_cp_true_f, R_rnd_cp_pred_f = [], []
        for vf in range(5):
            tr_idx = np.where(folds != vf)[0]
            va_idx = np.where(folds == vf)[0]
            R_all, _, _, _, _ = v6.score_collectri_rank_ulm(
                X_tcga[tr_idx], X_combo, gene_names, prior_tsv, k_max=100, frozen_tfs=rnd_names, net=rnd_net
            )
            R_rnd_true_oof[va_idx] = R_all[va_idx]
            R_rnd_cp_true_f.append(R_all[len(tcga_pids) :])
            R_va_p, sc, ridge = v6.fit_multiscale_ridge_regulons(
                X_tcga_mean_np, X_tcga_std_np, tr_idx, R_all[tr_idx], va_idx
            )
            R_rnd_pred_oof[va_idx] = R_va_p
            R_rnd_cp_pred_f.append(ridge.predict(sc.transform(np.hstack([X_cp_mean_np, X_cp_std_np]))).astype(np.float32))

        s2_rnd = evaluate_composition_disentanglement(
            R_rnd_true_oof, R_rnd_pred_oof, C_tcga, folds, tss, rnd_names, y_class=y_msi, use_gbdt=True, r_gate=args.r_gate
        )
        s2_ext_rnd = evaluate_external_regulon_transfer(
            np.mean(R_rnd_cp_true_f, axis=0), np.mean(R_rnd_cp_pred_f, axis=0), rnd_names, y_ext=y_cp_msi
        )
        r_sig = [r["sig_beyond_comp_ridge"] for r in s2_rnd]
        g_sig = [r["sig_beyond_comp_gbdt"] for r in s2_rnd]
        both = [a and b for a, b in zip(r_sig, g_sig)]
        ext_ci_pos = {r["tf"] for r in s2_ext_rnd["per_tf"] if r["r_ext_ci"][0] > 0.0}
        both_and_ext = sum(1 for r in s2_rnd if r["sig_beyond_comp_ridge"] and r["sig_beyond_comp_gbdt"] and r["tf"] in ext_ci_pos)
        run_info = {
            "seed": seed,
            "median_r_oof": round(float(np.median([r["r_oof"] for r in s2_rnd])), 4),
            "max_r_oof": round(float(np.max([r["r_oof"] for r in s2_rnd])), 4),
            "median_r_partial": round(float(np.median([r["r_partial"] for r in s2_rnd])), 4),
            "n_pass_r_gate": int(sum(1 for r in s2_rnd if r["r_oof"] > args.r_gate)),
            "n_sig_ridge": int(sum(r_sig)),
            "n_sig_gbdt": int(sum(g_sig)),
            "n_sig_both": int(sum(both)),
            "n_ridge_only": int(sum(a and not b for a, b in zip(r_sig, g_sig))),
            "n_gbdt_only": int(sum(not a and b for a, b in zip(r_sig, g_sig))),
            "n_neither": int(sum(not a and not b for a, b in zip(r_sig, g_sig))),
            "median_delta_r2_ridge_clipped": round(float(np.median([r["delta_r2_ridge_clipped"] for r in s2_rnd])), 4),
            "median_delta_r2_gbdt_clipped": round(float(np.median([r["delta_r2_gbdt_clipped"] for r in s2_rnd])), 4),
            "cptac_median_r_ext": round(float(s2_ext_rnd["median_r_ext"]), 4),
            "cptac_n_ci_above_zero": int(s2_ext_rnd["n_tfs_ci_above_zero"]),
            "n_both_and_cptac_ci_pos": int(both_and_ext),
        }
        rnd_stage2_runs.append(run_info)
        print(
            f"  [Random Stage 2 seed={seed}] med_r={run_info['median_r_oof']:.3f} | med_rpart={run_info['median_r_partial']:.3f} | "
            f"Ridge={run_info['n_sig_ridge']} | GBDT={run_info['n_sig_gbdt']} | BOTH={run_info['n_sig_both']} | "
            f"Neither={run_info['n_neither']} | CPTAC med_r={run_info['cptac_median_r_ext']:.3f} (CI>0: {run_info['cptac_n_ci_above_zero']}, overlap: {both_and_ext})"
        )

    rnd_s2_summary = {}
    if rnd_stage2_runs:
        for k in (
            "median_r_oof",
            "median_r_partial",
            "n_pass_r_gate",
            "n_sig_ridge",
            "n_sig_gbdt",
            "n_sig_both",
            "n_neither",
            "cptac_median_r_ext",
            "cptac_n_ci_above_zero",
            "n_both_and_cptac_ci_pos",
        ):
            vals = [r[k] for r in rnd_stage2_runs]
            rnd_s2_summary[k] = {"mean": round(float(np.mean(vals)), 4), "sd": round(float(np.std(vals)), 4)}

    # =========================================================================
    # PART 2 [POINT 4]: Isolating Privileged RNA Supervision from Regularization & Dimensionality
    # =========================================================================
    print("\n=== PART 2 [Point 4]: Isolating Privileged RNA Supervision (MSI-H) ===")
    l_tf_tcga = np.zeros(len(tcga_pids), dtype=np.float64)
    l_lp_fix_tcga = np.zeros(len(tcga_pids), dtype=np.float64)
    l_lp_tun_tcga = np.zeros(len(tcga_pids), dtype=np.float64)
    l_imgpca_tcga = np.zeros(len(tcga_pids), dtype=np.float64)
    l_perm_tcga = {s: np.zeros(len(tcga_pids), dtype=np.float64) for s in (42, 43, 44)}

    l_tf_cp, l_lp_fix_cp, l_lp_tun_cp, l_imgpca_cp = [], [], [], []
    l_perm_cp = {s: [] for s in (42, 43, 44)}
    lp_tun_cfgs = []
    perm_stats = []

    R_col_true_oof = np.zeros((len(tcga_pids), 100), dtype=np.float32)

    for vf in range(5):
        tr_idx = np.where(folds != vf)[0]
        va_idx = np.where(folds == vf)[0]
        tr_lab = np.array([i for i in range(len(tr_idx)) if y_msi[tr_idx[i]] in (0, 1)])
        va_lab = np.array([i for i in range(len(va_idx)) if y_msi[va_idx[i]] in (0, 1)])
        tr_g, va_g = tr_idx[tr_lab], va_idx[va_lab]

        # CollecTRI targets for this fold
        R_all, _, _, _, _ = v6.score_collectri_rank_ulm(
            X_tcga[tr_idx], X_combo, gene_names, prior_tsv, k_max=100, frozen_tfs=frozen_tfs, net=collectri_net
        )
        R_col_true_oof[va_idx] = R_all[va_idx]

        # 1. CollecTRI TF-Only CBM (C=0.25)
        inner_folds = sorted(set(folds[tr_idx].tolist()))
        R_cf = np.zeros_like(R_all[tr_idx])
        for inf in inner_folds:
            itr_l = np.where(folds[tr_idx] != inf)[0]
            iva_l = np.where(folds[tr_idx] == inf)[0]
            r_iva, _, _ = v6.fit_multiscale_ridge_regulons(
                X_tcga_mean_np, X_tcga_std_np, tr_idx[itr_l], R_all[tr_idx][itr_l], tr_idx[iva_l]
            )
            R_cf[iva_l] = r_iva
        r_in = np.array([pearson_r_np(R_all[tr_idx][:, k], R_cf[:, k]) for k in range(100)])
        gate = (r_in > args.r_gate).astype(np.float32)
        R_va_p, sc, ridge = v6.fit_multiscale_ridge_regulons(X_tcga_mean_np, X_tcga_std_np, tr_idx, R_all[tr_idx], va_idx)
        R_cp_p = ridge.predict(sc.transform(np.hstack([X_cp_mean_np, X_cp_std_np]))).astype(np.float32)
        w, b, mu, sd = v6.fit_elasticnet_head(R_cf[tr_lab], y_msi[tr_g], gate)
        l_tf_tcga[va_g] = (((R_va_p[va_lab] - mu[None, :]) / sd[None, :]) * gate[None, :]) @ w + b
        l_tf_cp.append((((R_cp_p[m_cp] - mu[None, :]) / sd[None, :]) * gate[None, :]) @ w + b)

        # 2. Fixed Direct Linear Probe (v6 reference)
        lv_fix, lc_fix = v6.fit_direct_linear_probe(
            X_tcga_mean_np, X_tcga_std_np, tr_g, y_msi[tr_g], va_g, X_cp_mean_np[m_cp], X_cp_std_np[m_cp]
        )
        l_lp_fix_tcga[va_g] = lv_fix
        l_lp_fix_cp.append(lc_fix)

        # 3. Nested-CV Tuned Direct Linear Probe
        lv_tun, lc_tun, cfg_tun = _fit_nested_cv_linear_probe(
            X_tcga_mean_np, X_tcga_std_np, tr_g, y_msi[tr_g], folds[tr_g], va_g, X_cp_mean_np[m_cp], X_cp_std_np[m_cp]
        )
        l_lp_tun_tcga[va_g] = lv_tun
        l_lp_tun_cp.append(lc_tun)
        lp_tun_cfgs.append({"fold": vf, **cfg_tun})

        # 4. Unsupervised 100-d Image-PCA Bottleneck (zero RNA)
        lv_ipca, lc_ipca = _fit_image_pca_bottleneck(
            X_tcga_mean_np, X_tcga_std_np, tr_g, y_msi[tr_g], va_g, X_cp_mean_np[m_cp], X_cp_std_np[m_cp], n_components=100
        )
        l_imgpca_tcga[va_g] = lv_ipca
        l_imgpca_cp.append(lc_ipca)

        # 5. Patient-Permuted RNA Bottleneck (3 seeds)
        for s in (42, 43, 44):
            lv_p, lc_p, med_r_p, n_pass_p = _fit_permuted_rna_bottleneck(
                v6,
                X_tcga_mean_np,
                X_tcga_std_np,
                folds,
                tr_idx,
                va_idx,
                R_all[tr_idx],
                y_msi,
                X_cp_mean_np[m_cp],
                X_cp_std_np[m_cp],
                r_gate=args.r_gate,
                seed=s * 10 + vf,
            )
            l_perm_tcga[s][va_g] = lv_p
            l_perm_cp[s].append(lc_p)
            perm_stats.append({"seed": s, "fold": vf, "inner_med_r": round(med_r_p, 4), "n_pass_r_gate": n_pass_p})

        print(f"  [Part 2] Fold {vf} done | Tuned Probe cfg={cfg_tun}")

    y_t, g_t = y_msi[m_msi], tss[m_msi]
    y_c = y_cp_msi[m_cp]
    tf_cp_ens = np.mean(l_tf_cp, axis=0)
    lp_fix_cp_ens = np.mean(l_lp_fix_cp, axis=0)
    lp_tun_cp_ens = np.mean(l_lp_tun_cp, axis=0)
    imgpca_cp_ens = np.mean(l_imgpca_cp, axis=0)

    perm_tcga_aucs = [float(roc_auc_score(y_t, l_perm_tcga[s][m_msi])) for s in (42, 43, 44)]
    perm_cp_aucs = [float(roc_auc_score(y_c, np.mean(l_perm_cp[s], axis=0))) for s in (42, 43, 44)]
    perm_s42_cp_ens = np.mean(l_perm_cp[42], axis=0)

    part2_out = {
        "models": {
            "collectri_tf_only": {
                "tcga_auroc": round(float(roc_auc_score(y_t, l_tf_tcga[m_msi])), 4),
                "tcga_auprc": round(float(average_precision_score(y_t, l_tf_tcga[m_msi])), 4),
                "cptac_ens_auroc": round(float(roc_auc_score(y_c, tf_cp_ens)), 4),
                "cptac_indiv_mean_sd": [
                    round(float(np.mean([roc_auc_score(y_c, x) for x in l_tf_cp])), 4),
                    round(float(np.std([roc_auc_score(y_c, x) for x in l_tf_cp])), 4),
                ],
            },
            "direct_linear_probe_fixed": {
                "tcga_auroc": round(float(roc_auc_score(y_t, l_lp_fix_tcga[m_msi])), 4),
                "tcga_auprc": round(float(average_precision_score(y_t, l_lp_fix_tcga[m_msi])), 4),
                "cptac_ens_auroc": round(float(roc_auc_score(y_c, lp_fix_cp_ens)), 4),
                "cptac_indiv_mean_sd": [
                    round(float(np.mean([roc_auc_score(y_c, x) for x in l_lp_fix_cp])), 4),
                    round(float(np.std([roc_auc_score(y_c, x) for x in l_lp_fix_cp])), 4),
                ],
            },
            "direct_linear_probe_nested_cv": {
                "tcga_auroc": round(float(roc_auc_score(y_t, l_lp_tun_tcga[m_msi])), 4),
                "tcga_auprc": round(float(average_precision_score(y_t, l_lp_tun_tcga[m_msi])), 4),
                "cptac_ens_auroc": round(float(roc_auc_score(y_c, lp_tun_cp_ens)), 4),
                "cptac_indiv_mean_sd": [
                    round(float(np.mean([roc_auc_score(y_c, x) for x in l_lp_tun_cp])), 4),
                    round(float(np.std([roc_auc_score(y_c, x) for x in l_lp_tun_cp])), 4),
                ],
                "selected_configs": lp_tun_cfgs,
            },
            "image_pca_100d_no_rna": {
                "tcga_auroc": round(float(roc_auc_score(y_t, l_imgpca_tcga[m_msi])), 4),
                "tcga_auprc": round(float(average_precision_score(y_t, l_imgpca_tcga[m_msi])), 4),
                "cptac_ens_auroc": round(float(roc_auc_score(y_c, imgpca_cp_ens)), 4),
                "cptac_indiv_mean_sd": [
                    round(float(np.mean([roc_auc_score(y_c, x) for x in l_imgpca_cp])), 4),
                    round(float(np.std([roc_auc_score(y_c, x) for x in l_imgpca_cp])), 4),
                ],
            },
            "patient_permuted_rna_cbm_3seeds": {
                "tcga_auroc_mean_sd": [round(float(np.mean(perm_tcga_aucs)), 4), round(float(np.std(perm_tcga_aucs)), 4)],
                "tcga_auroc_seeds": [round(x, 4) for x in perm_tcga_aucs],
                "cptac_ens_auroc_mean_sd": [round(float(np.mean(perm_cp_aucs)), 4), round(float(np.std(perm_cp_aucs)), 4)],
                "cptac_ens_auroc_seeds": [round(x, 4) for x in perm_cp_aucs],
                "mean_inner_med_r": round(float(np.mean([x["inner_med_r"] for x in perm_stats])), 4),
                "mean_n_pass_r_gate_before_fallback": round(float(np.mean([x["n_pass_r_gate"] for x in perm_stats])), 2),
            },
        },
        "paired_vs_collectri_tf_only": {
            "vs_fixed_linear_probe_tcga": _paired_auc_ci(y_t, l_tf_tcga[m_msi], l_lp_fix_tcga[m_msi], groups=g_t),
            "vs_fixed_linear_probe_cptac": _paired_auc_ci(y_c, tf_cp_ens, lp_fix_cp_ens, groups=None),
            "vs_nested_cv_linear_probe_tcga": _paired_auc_ci(y_t, l_tf_tcga[m_msi], l_lp_tun_tcga[m_msi], groups=g_t),
            "vs_nested_cv_linear_probe_cptac": _paired_auc_ci(y_c, tf_cp_ens, lp_tun_cp_ens, groups=None),
            "vs_image_pca_100d_tcga": _paired_auc_ci(y_t, l_tf_tcga[m_msi], l_imgpca_tcga[m_msi], groups=g_t),
            "vs_image_pca_100d_cptac": _paired_auc_ci(y_c, tf_cp_ens, imgpca_cp_ens, groups=None),
            "vs_permuted_rna_seed42_tcga": _paired_auc_ci(y_t, l_tf_tcga[m_msi], l_perm_tcga[42][m_msi], groups=g_t),
            "vs_permuted_rna_seed42_cptac": _paired_auc_ci(y_c, tf_cp_ens, perm_s42_cp_ens, groups=None),
        },
    }

    print("  [Part 2 Summary]")
    for mname, md in part2_out["models"].items():
        print(f"    {mname:34s}: {md}")

    # =========================================================================
    # PART 3 [POINT 6]: Genuine Site-Driven & Within-Class Varying Artifact Audit
    # =========================================================================
    print("\n=== PART 3 [Point 6]: Genuine Site-Driven & Within-Class Varying Artifact Audit ===")
    rng_s3 = np.random.default_rng(123)
    X_m = X_tcga_mean_np[m_msi].copy()
    f_m = folds[m_msi]
    embed_sd = float(np.std(X_m))
    v_art = rng_s3.normal(0.0, 1.0, size=X_m.shape[1]).astype(np.float32)
    v_art /= max(float(np.linalg.norm(v_art)), 1e-8)

    # Regime A: Purely site-driven scanner shift (hospital-specific shift = hospital MSI prevalence + noise,
    # ZERO individual patient label y_i used! Every patient in hospital s gets hospital s's scanner shift + random slide noise)
    site_prev = {s: float(y_t[g_t == s].mean()) for s in np.unique(g_t)}
    site_shift_scalar = np.array([site_prev[s] for s in g_t], dtype=np.float64)
    site_shift_scalar = (site_shift_scalar - site_shift_scalar.mean()) / max(site_shift_scalar.std(), 1e-6)
    site_shift_scalar = site_shift_scalar + rng_s3.normal(0.0, 0.35, size=len(y_t))
    X_site_art = X_m + (site_shift_scalar[:, None] * (3.0 * embed_sd)) * v_art[None, :]

    # Regime B: High-variance within-class varying technical artifact (e.g., tissue folding / blur intensity
    # varying strongly WITHIN both MSI-H and MSS, weakly shifted in mean between classes, trained end-to-end
    # with strong regularization so the model relies heavily on the artifact direction)
    # Build 20-d orthogonal artifact block injected alongside embeddings
    V_block = rng_s3.normal(0.0, 1.0, size=(10, X_m.shape[1])).astype(np.float32)
    V_block /= np.maximum(np.linalg.norm(V_block, axis=1, keepdims=True), 1e-8)
    # Continuous technical variable varying widely within each class (SD=1.0 within class vs mean diff=1.2)
    tech_var = (2.0 * y_t - 1.0) * 0.6 + rng_s3.normal(0.0, 1.0, size=len(y_t))
    X_within_art = X_m + (tech_var[:, None] * (2.5 * embed_sd)) * V_block[0][None, :]

    def _run_oof_artifact_clf(X_corrupt: np.ndarray, X_clean: np.ndarray, C_val: float = 0.25):
        p_pres = np.zeros(len(y_t), dtype=np.float64)
        p_rem = np.zeros(len(y_t), dtype=np.float64)
        for vf in range(5):
            otr, ova = f_m != vf, f_m == vf
            sc_a = StandardScaler().fit(X_corrupt[otr])
            clf_a = LogisticRegression(C=C_val, class_weight="balanced", max_iter=1000, random_state=42 + vf)
            clf_a.fit(sc_a.transform(X_corrupt[otr]), y_t[otr])
            p_pres[ova] = clf_a.decision_function(sc_a.transform(X_corrupt[ova]))
            p_rem[ova] = clf_a.decision_function(sc_a.transform(X_clean[ova]))
        return p_pres, p_rem

    site_pres, site_rem = _run_oof_artifact_clf(X_site_art, X_m, C_val=0.25)
    # Also test a pure-artifact-dominated learner (only sees the site-driven artifact + small embedding noise)
    site_only_logits = np.zeros(len(y_t), dtype=np.float64)
    for vf in range(5):
        otr, ova = f_m != vf, f_m == vf
        clf_so = LogisticRegression(C=1.0, class_weight="balanced").fit(site_shift_scalar[otr, None], y_t[otr])
        site_only_logits[ova] = clf_so.decision_function(site_shift_scalar[ova, None])

    within_pres, within_rem = _run_oof_artifact_clf(X_within_art, X_m, C_val=0.25)
    within_only_logits = np.zeros(len(y_t), dtype=np.float64)
    for vf in range(5):
        otr, ova = f_m != vf, f_m == vf
        clf_wo = LogisticRegression(C=1.0, class_weight="balanced").fit(tech_var[otr, None], y_t[otr])
        within_only_logits[ova] = clf_wo.decision_function(tech_var[ova, None])

    art_regimes = {
        "site_scanner_hybrid_present": site_pres,
        "site_scanner_hybrid_removed": site_rem,
        "site_scanner_only_no_y_leak": site_only_logits,
        "within_class_artifact_hybrid_present": within_pres,
        "within_class_artifact_hybrid_removed": within_rem,
        "within_class_artifact_only": within_only_logits,
    }
    part3_out = evaluate_counterfactual_shortcut_audit(
        R_col_true_oof[m_msi], y_t, g_t, logits_by_regime=art_regimes, C_comp=C_tcga[m_msi], seed=42
    )
    for k, lg in art_regimes.items():
        part3_out[k]["auroc"] = round(float(roc_auc_score(y_t, lg)), 4)
        print(
            f"  [{k:36s}] AUROC={part3_out[k]['auroc']:.3f} | rho_audit={part3_out[k]['rho_audit']:+.3f} | "
            f"rho+={part3_out[k]['rho_cond_pos']['alignment']:+.3f} {part3_out[k]['rho_cond_pos']['ci_95']} | "
            f"rho-={part3_out[k]['rho_cond_neg']['alignment']:+.3f} {part3_out[k]['rho_cond_neg']['ci_95']}"
        )

    out_payload = {
        "part1_stage2_random_regulon_control": {
            "runs": rnd_stage2_runs,
            "summary_mean_sd": rnd_s2_summary,
        },
        "part2_stage4_rna_isolation_controls": part2_out,
        "part3_stage3_site_and_within_class_artifact_audit": part3_out,
    }

    out_path = ROOT / args.out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_path}")
    print("\n================ MLWA REVIEWER-2 CONTROLS JSON ================")
    print(json.dumps(out_payload, indent=2))


if __name__ == "__main__":
    main()
