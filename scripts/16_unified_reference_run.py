#!/usr/bin/env python3
"""SINGLE UNIFIED REFERENCE RUN FOR MLWA STAGES 3 & 4 (~5 min on Kaggle GPU T4).

Guarantees 100% exact numerical consistency across ALL tables, figures, abstract, and text
by loading the cached 609+106 Phikon-v2 .h5 embeddings ONCE (strictly float32 slide stats)
and running EVERY Stage 3 and Stage 4 model, control, ablation, calibration, and audit
from that exact single frozen feature cache:

  1. ALL Stage 4 MSI-H & Pathologic Stage III/IV models (unified C = 0.25 SAGA head):
     - CollecTRI TF-Only CBM (main + single-fold CPTAC-2 + K-sweep + Fold 0 weight stability)
     - RNA-PCA CBM (100 PCs)
     - Random-Regulon CBM (100 matched random regulons)
     - Fixed Direct Linear Probe [mu, sigma] (C = 0.25)
     - Nested-CV Tuned Direct Linear Probe [mu, sigma] (inner site-disjoint CV over C & L2/ENet)
     - Unsupervised 100-D Image-PCA Bottleneck (train-only, no RNA)
     - 3-Seed Patient-Permuted RNA Bottleneck (paired Delta computed against exact 3-seed mean!)
     - 3-Seed Ensembled Black-Box ABMIL (raw pooled AND label-free per-hospital site-z!)
     - MeanPool-MLP (2nd black-box architecture)
     - Secondary Stage 4B Orthogonalized Residual Branch (Combined + Residual-Only + Shapley Var)
  2. Comparative Concept Ablation (k=5, 10, 20; top-k / 50-seed random-k / bottom-k; L1/L2)
     across CollecTRI, Random-Regulon, and RNA-PCA on the EXACT same fold heads.
  3. Robustness Checks: Fold 0 exclusion, 11-hospital macro-AUROC, Fold 0 vs Folds 1-4
     CollecTRI weight correlation, measured-RNA substitution (weighted & unweighted).
  4. Stage 3 Post-Hoc Audit with explicit pre-specified decision rule:
     - Clean ABMIL (seed-averaged 3-seed ensemble), MeanPool-MLP, TF-Only CBM (circular check)
     - Non-degenerate negative controls (Random-Noise logits, Within-Class Technical Artifact,
       Site-Scanner Shift + within-hospital slide noise — replacing degenerate constant-per-site null)
     - Graded label-correlated sweep gamma in {0.0, 0.2, 0.4, 0.6, 0.8, 1.0} + reversal
     - Trained Stain Hybrid (present / removed) & OOF RNA-Oracle ceiling
     - Stage 3 audit comparison across CollecTRI vs. Matched Random-Regulons vs. RNA-PCA!
     - Calibrated error dissection (train-fold prevalence-matched & F1 thresholds + cross-fitted RNA centroids).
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
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he2regulon.stage2_disentanglement import pearson_r_np
from he2regulon.stage3_audit import evaluate_counterfactual_shortcut_audit
from he2regulon.stage4_model import (
    TwoStageRegulonClassifier,
    decompose_logit_variance,
    measured_rna_concept_substitution,
    orthogonality_loss,
)


def _load_mod(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _label_free_site_zscore(logits: np.ndarray, tss: np.ndarray, min_site_n: int = 5) -> np.ndarray:
    out = logits.astype(np.float64).copy()
    g_mu, g_sd = float(np.mean(out)), max(float(np.std(out)), 1e-6)
    for s in np.unique(tss):
        idx = np.where(tss == s)[0]
        if len(idx) >= min_site_n and float(np.std(out[idx])) > 1e-6:
            out[idx] = (out[idx] - float(np.mean(out[idx]))) / float(np.std(out[idx]))
        else:
            out[idx] = (out[idx] - g_mu) / g_sd
    return out


def _hospital_macro_auroc(y: np.ndarray, logits: np.ndarray, tss: np.ndarray) -> tuple[float, float, int]:
    aucs = []
    for s in np.unique(tss):
        m = tss == s
        if int((y[m] == 1).sum()) >= 2 and int((y[m] == 0).sum()) >= 2:
            aucs.append(float(roc_auc_score(y[m], logits[m])))
    return round(float(np.mean(aucs)), 4), round(float(np.std(aucs)), 4), len(aucs)


def _paired_ci(
    y: np.ndarray,
    s_mod: np.ndarray,
    s_ref: np.ndarray,
    groups: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    auc = float(roc_auc_score(y, s_mod))
    auprc = float(average_precision_score(y, s_mod))
    ref_auc = float(roc_auc_score(y, s_ref))
    aucs, deltas = [], []
    if groups is not None:
        uniq = np.unique(groups)
        g_idx = [np.where(groups == g)[0] for g in uniq]
        for _ in range(n_boot):
            pick = rng.integers(0, len(uniq), size=len(uniq))
            idx = np.concatenate([g_idx[p] for p in pick])
            if len(np.unique(y[idx])) < 2:
                continue
            a1 = float(roc_auc_score(y[idx], s_mod[idx]))
            a0 = float(roc_auc_score(y[idx], s_ref[idx]))
            aucs.append(a1)
            deltas.append(a1 - a0)
    else:
        n = len(y)
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            if len(np.unique(y[idx])) < 2:
                continue
            a1 = float(roc_auc_score(y[idx], s_mod[idx]))
            a0 = float(roc_auc_score(y[idx], s_ref[idx]))
            aucs.append(a1)
            deltas.append(a1 - a0)
    return {
        "auroc": round(auc, 4),
        "auroc_ci_95": [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)],
        "auprc": round(auprc, 4),
        "delta_auroc": round(auc - ref_auc, 4),
        "delta_ci_95": [round(float(np.percentile(deltas, 2.5)), 4), round(float(np.percentile(deltas, 97.5)), 4)],
    }


def _paired_ci_multiseed_mean(
    y: np.ndarray,
    s_mod: np.ndarray,
    s_ref_list: list[np.ndarray],
    groups: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap CI for AUROC(s_mod) - mean_s AUROC(s_ref_s) so Delta matches exact mean difference."""
    rng = np.random.default_rng(seed)
    auc_m = float(roc_auc_score(y, s_mod))
    ref_aucs = [float(roc_auc_score(y, sr)) for sr in s_ref_list]
    mean_ref = float(np.mean(ref_aucs))
    deltas = []
    if groups is not None:
        uniq = np.unique(groups)
        g_idx = [np.where(groups == g)[0] for g in uniq]
        for _ in range(n_boot):
            pick = rng.integers(0, len(uniq), size=len(uniq))
            idx = np.concatenate([g_idx[p] for p in pick])
            if len(np.unique(y[idx])) < 2:
                continue
            a1 = float(roc_auc_score(y[idx], s_mod[idx]))
            a0 = float(np.mean([roc_auc_score(y[idx], sr[idx]) for sr in s_ref_list]))
            deltas.append(a1 - a0)
    else:
        n = len(y)
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            if len(np.unique(y[idx])) < 2:
                continue
            a1 = float(roc_auc_score(y[idx], s_mod[idx]))
            a0 = float(np.mean([roc_auc_score(y[idx], sr[idx]) for sr in s_ref_list]))
            deltas.append(a1 - a0)
    return {
        "auroc_mod": round(auc_m, 4),
        "auroc_ref_mean_sd": [round(mean_ref, 4), round(float(np.std(ref_aucs)), 4)],
        "auroc_ref_seeds": [round(x, 4) for x in ref_aucs],
        "delta_auroc": round(auc_m - mean_ref, 4),
        "delta_ci_95": [round(float(np.percentile(deltas, 2.5)), 4), round(float(np.percentile(deltas, 97.5)), 4)],
    }


def _audit_pass_rule(entry: dict[str, Any]) -> str:
    """Explicit pre-specified Stage 3 screening rule:
    PASS iff global rho_audit > 0 (p < 0.05) AND BOTH within-class 95% CIs strictly exceed 0."""
    g_ok = (entry["rho_audit"] > 0.0) and (entry["pval"] < 0.05)
    p_ok = entry["rho_cond_pos"]["ci_95"][0] > 0.0
    n_ok = entry["rho_cond_neg"]["ci_95"][0] > 0.0
    if g_ok and p_ok and n_ok:
        return "PASS (aligned)"
    return "FAIL (flagged)"


def main() -> None:
    parser = argparse.ArgumentParser(description="Single Unified MLWA Reference Run (Stages 3 & 4).")
    parser.add_argument("--tcga-feats", required=True)
    parser.add_argument("--cptac-feats", required=True)
    parser.add_argument("--out-dir", default="results/v6_real_results")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--max-patches", type=int, default=2000)
    parser.add_argument("--r-gate", type=float, default=0.30)
    parser.add_argument("--abmil-seeds", default="42,43,44")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    abmil_seeds = [int(s.strip()) for s in args.abmil_seeds.split(",") if s.strip()]
    v6 = _load_mod("v6_mod", "scripts/11_run_stages2_3_4_gpu.py")
    m14 = _load_mod("m14_mod", "scripts/14_mlwa_extra_gpu_controls.py")
    m15 = _load_mod("m15_mod", "scripts/15_mlwa_reviewer2_controls.py")

    print(f"[UNIFIED-REF] Device={device} | ABMIL seeds={abmil_seeds} | max_patches={args.max_patches}")

    # 1. Load RNA, splits, confounders & Phikon-v2 bags ONCE (strictly float32 slide stats via pack_bags_tensor)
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
    with (ROOT / "data/manifests/cptac_crc_cohort.csv").open("r", encoding="utf-8") as f:
        cp_stg_map = {r["patient_id"]: r["stage_advanced"] for r in csv.DictReader(f)}

    tcga_fdir, cptac_fdir = Path(args.tcga_feats), Path(args.cptac_feats)
    tcga_pids = [p for p in tcga_pids_all if p in split_map and (tcga_fdir / f"{p}.h5").exists()]
    cptac_pids = [p for p in cptac_pids_all if (cptac_fdir / f"{p}.h5").exists()]
    print(f"[DATA] Matched paired H&E+RNA: TCGA={len(tcga_pids)}, CPTAC={len(cptac_pids)}")

    tcga_bags = [v6.load_bag(tcga_fdir / f"{p}.h5", max_patches=args.max_patches, seed=i) for i, p in enumerate(tqdm(tcga_pids, desc="Load TCGA .h5"))]
    cptac_bags = [v6.load_bag(cptac_fdir / f"{p}.h5", max_patches=args.max_patches, seed=i) for i, p in enumerate(tqdm(cptac_pids, desc="Load CPTAC .h5"))]
    d_in = tcga_bags[0].shape[1]

    X_tcga_pad, M_tcga_pad, X_tcga_mean, X_tcga_mean_np, X_tcga_std_np = v6.pack_bags_tensor(tcga_bags, device=device, label="TCGA")
    X_cp_pad, M_cp_pad, _, X_cp_mean_np, X_cp_std_np = v6.pack_bags_tensor(cptac_bags, device=device, label="CPTAC")
    cp_all_idx = np.arange(len(cptac_pids), dtype=np.int64)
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
    y_stg = np.array([int(split_map[p]["stage_advanced"]) if split_map[p]["stage_advanced"] in ("0", "1") else -1 for p in tcga_pids])
    y_cp_msi = np.array([int(cp_msi_map[p]) if cp_msi_map.get(p) in ("0", "1") else -1 for p in cptac_pids])
    y_cp_stg = np.array([int(cp_stg_map[p]) if cp_stg_map.get(p) in ("0", "1") else -1 for p in cptac_pids])
    m_msi, m_stg = y_msi >= 0, y_stg >= 0
    m_cp_msi, m_cp_stg = y_cp_msi >= 0, y_cp_stg >= 0

    C_tcga = v6.build_proxy_composition_covariates(
        X_tcga, gene_names, [anat_map.get(p, "Unspecified") for p in tcga_pids], ROOT / "data/processed/cellvit_fractions.csv", tcga_pids
    )
    prior_tsv = ROOT / "data/prior/collectri_human.tsv"
    frozen_tfs, collectri_net = v6.select_frozen_collectri_panel(gene_names, prior_tsv, k_max=100)
    rnd_names_fixed, rnd_net_fixed = m15._build_frozen_random_regulon_net(gene_names, frozen_tfs, collectri_net, seed=42)

    # =========================================================================
    # PART 1: UNIFIED STAGE 4 LINEAR MODELS, CONTROLS, ABLATIONS & STAGE 4B RESIDUAL
    # =========================================================================
    print("\n=== PART 1: Unified Stage 4 Models, Controls, Ablations & Residual (MSI-H + Stage III/IV) ===")
    R_col_true_oof = np.zeros((len(tcga_pids), 100), dtype=np.float32)
    R_col_pred_oof = np.zeros((len(tcga_pids), 100), dtype=np.float32)
    R_rnd_true_oof = np.zeros((len(tcga_pids), 100), dtype=np.float32)
    R_pca_true_oof = np.zeros((len(tcga_pids), 100), dtype=np.float32)

    # Storage for ALL linear/residual models on both endpoints
    LIN_MODELS = (
        "tf_only",
        "pca_cbm",
        "random_regulon_cbm",
        "linear_probe_fixed",
        "linear_probe_nested_cv",
        "image_pca_100d",
        "meanpool_mlp",
        "residual_only",
        "combined",
    )
    oof = {t: {m: np.zeros(len(tcga_pids), dtype=np.float64) for m in LIN_MODELS} for t in ("msi_high", "stage_advanced")}
    cp_folds = {t: {m: [] for m in LIN_MODELS if m != "meanpool_mlp"} for t in ("msi_high", "stage_advanced")}
    perm_oof_msi = {s: np.zeros(len(tcga_pids), dtype=np.float64) for s in (42, 43, 44)}
    perm_cp_msi = {s: [] for s in (42, 43, 44)}
    perm_inner_rs, perm_n_pass = [], []

    bundles_msi = {"collectri_tf_only": [], "random_regulon_cbm": [], "pca_cbm": []}
    ksweep_oof = {K: np.zeros(len(tcga_pids), dtype=np.float64) for K in (25, 50, 75, 100)}
    ksweep_cp = {K: [] for K in (25, 50, 75, 100)}
    ksweep_active = {K: [] for K in (25, 50, 75, 100)}
    fold_tf_weights_msi = []
    sub_results_msi = []
    var_decomp_msi = []
    lp_tun_cfgs_msi = []

    for vf in range(5):
        tr_idx = np.where(folds != vf)[0]
        va_idx = np.where(folds == vf)[0]
        R_col_all, _, _, W_f, X_rk_f = v6.score_collectri_rank_ulm(
            X_tcga[tr_idx], X_combo, gene_names, prior_tsv, k_max=100, frozen_tfs=frozen_tfs, net=collectri_net
        )
        R_rnd_all, _, _, _, _ = v6.score_collectri_rank_ulm(
            X_tcga[tr_idx], X_combo, gene_names, prior_tsv, k_max=100, frozen_tfs=rnd_names_fixed, net=rnd_net_fixed
        )
        _, R_pca_all = v6.score_random_null_and_pca(X_rk_f, tr_idx, W_f, k_max=100, seed=42 + vf)

        R_col_true_oof[va_idx] = R_col_all[va_idx]
        R_rnd_true_oof[va_idx] = R_rnd_all[va_idx]
        R_pca_true_oof[va_idx] = R_pca_all[va_idx]

        # Precompute inner cross-fitted & outer H&E predictions for CollecTRI, Random, PCA ONCE
        def _cf_and_outer(R_tr_src: np.ndarray):
            inner_folds = sorted(set(folds[tr_idx].tolist()))
            R_cf = np.zeros_like(R_tr_src)
            for inf in inner_folds:
                itr_l = np.where(folds[tr_idx] != inf)[0]
                iva_l = np.where(folds[tr_idx] == inf)[0]
                r_iva, _, _ = v6.fit_multiscale_ridge_regulons(
                    X_tcga_mean_np, X_tcga_std_np, tr_idx[itr_l], R_tr_src[itr_l], tr_idx[iva_l]
                )
                R_cf[iva_l] = r_iva
            r_in = np.array([pearson_r_np(R_tr_src[:, k], R_cf[:, k]) for k in range(100)])
            gmask = (r_in > args.r_gate).astype(np.float32)
            if gmask.sum() < 5:
                gmask = np.zeros(100, dtype=np.float32)
                gmask[np.argsort(r_in)[-15:]] = 1.0
            R_va_p, sc, ridge = v6.fit_multiscale_ridge_regulons(X_tcga_mean_np, X_tcga_std_np, tr_idx, R_tr_src, va_idx)
            R_cp_p = ridge.predict(sc.transform(np.hstack([X_cp_mean_np, X_cp_std_np]))).astype(np.float32)
            return R_cf, r_in, gmask, R_va_p, R_cp_p

        R_cf_col, r_in_col, g_col, R_va_col, R_cp_col = _cf_and_outer(R_col_all[tr_idx])
        R_cf_rnd, _, g_rnd, R_va_rnd, R_cp_rnd = _cf_and_outer(R_rnd_all[tr_idx])
        R_cf_pca, _, g_pca, R_va_pca, R_cp_pca = _cf_and_outer(R_pca_all[tr_idx])
        R_col_pred_oof[va_idx] = R_va_col

        for tname, y_vec in [("msi_high", y_msi), ("stage_advanced", y_stg)]:
            tr_lab = np.array([i for i in range(len(tr_idx)) if y_vec[tr_idx[i]] in (0, 1)])
            va_lab = np.array([i for i in range(len(va_idx)) if y_vec[va_idx[i]] in (0, 1)])
            tr_g, va_g = tr_idx[tr_lab], va_idx[va_lab]

            # 1. CollecTRI TF-Only CBM
            w_c, b_c, mu_c, sd_c = v6.fit_elasticnet_head(R_cf_col[tr_lab], y_vec[tr_g], g_col)
            l_col_va = (((R_va_col[va_lab] - mu_c[None, :]) / sd_c[None, :]) * g_col[None, :]) @ w_c + b_c
            l_col_cp = (((R_cp_col - mu_c[None, :]) / sd_c[None, :]) * g_col[None, :]) @ w_c + b_c
            oof[tname]["tf_only"][va_g] = l_col_va
            cp_folds[tname]["tf_only"].append(l_col_cp)

            # 2. Random-Regulon CBM
            w_r, b_r, mu_r, sd_r = v6.fit_elasticnet_head(R_cf_rnd[tr_lab], y_vec[tr_g], g_rnd)
            oof[tname]["random_regulon_cbm"][va_g] = (((R_va_rnd[va_lab] - mu_r[None, :]) / sd_r[None, :]) * g_rnd[None, :]) @ w_r + b_r
            cp_folds[tname]["random_regulon_cbm"].append((((R_cp_rnd - mu_r[None, :]) / sd_r[None, :]) * g_rnd[None, :]) @ w_r + b_r)

            # 3. RNA-PCA CBM
            w_p, b_p, mu_p, sd_p = v6.fit_elasticnet_head(R_cf_pca[tr_lab], y_vec[tr_g], g_pca)
            oof[tname]["pca_cbm"][va_g] = (((R_va_pca[va_lab] - mu_p[None, :]) / sd_p[None, :]) * g_pca[None, :]) @ w_p + b_p
            cp_folds[tname]["pca_cbm"].append((((R_cp_pca - mu_p[None, :]) / sd_p[None, :]) * g_pca[None, :]) @ w_p + b_p)

            # 4. Fixed Direct Linear Probe
            lv_fix, lc_fix = v6.fit_direct_linear_probe(
                X_tcga_mean_np, X_tcga_std_np, tr_g, y_vec[tr_g], va_g, X_cp_mean_np, X_cp_std_np
            )
            oof[tname]["linear_probe_fixed"][va_g] = lv_fix
            cp_folds[tname]["linear_probe_fixed"].append(lc_fix)

            # 5. Nested-CV Tuned Direct Linear Probe
            lv_tun, lc_tun, cfg_tun = m15._fit_nested_cv_linear_probe(
                X_tcga_mean_np, X_tcga_std_np, tr_g, y_vec[tr_g], folds[tr_g], va_g, X_cp_mean_np, X_cp_std_np
            )
            oof[tname]["linear_probe_nested_cv"][va_g] = lv_tun
            cp_folds[tname]["linear_probe_nested_cv"].append(lc_tun)

            # 6. Unsupervised 100-D Image-PCA Bottleneck (no RNA)
            lv_ipca, lc_ipca = m15._fit_image_pca_bottleneck(
                X_tcga_mean_np, X_tcga_std_np, tr_g, y_vec[tr_g], va_g, X_cp_mean_np, X_cp_std_np, n_components=100
            )
            oof[tname]["image_pca_100d"][va_g] = lv_ipca
            cp_folds[tname]["image_pca_100d"].append(lc_ipca)

            # 7. MeanPool-MLP (2nd black-box architecture)
            oof[tname]["meanpool_mlp"][va_g] = v6.train_meanpool_mlp(
                X_tcga_mean, tr_g, y_vec[tr_g], va_g, d_in=d_in, device=device,
                epochs=max(40, args.epochs), patience=args.patience, seed=99 + vf
            )

            # 8. Secondary Stage 4B Residual Branch
            torch.manual_seed(77 + vf)
            model_reg = TwoStageRegulonClassifier(d_in=d_in, n_regulons=100, dropout=0.35).to(device)
            model_reg.set_crossfitted_linear_head(w_c, b_c, mu_c, sd_c, g_col)
            model_reg.freeze_bottleneck_for_stage_b()
            res_params = list(model_reg.mil_res.parameters()) + list(model_reg.cls_res.parameters())
            res_epochs = max(25, args.epochs // 2)
            opt_res = torch.optim.AdamW(res_params, lr=3e-4, weight_decay=1e-2)
            sched_res = torch.optim.lr_scheduler.CosineAnnealingLR(opt_res, T_max=res_epochs, eta_min=1e-6)
            use_amp = device.startswith("cuda")
            scaler_res = torch.amp.GradScaler("cuda", enabled=use_amp)
            sub_tr_r, sub_va_r = v6._split_internal_val(len(tr_g), y=y_vec[tr_g], val_frac=0.15, seed=77 + vf)
            pos_w = torch.tensor([(y_vec[tr_g[sub_tr_r]] == 0).sum() / max(1, (y_vec[tr_g[sub_tr_r]] == 1).sum())], dtype=torch.float32, device=device)
            y_tr_g_t = torch.as_tensor(y_vec[tr_g], dtype=torch.float32, device=device)
            l_reg_tr_cf = torch.tensor(
                (((R_cf_col[tr_lab] - mu_c[None, :]) / sd_c[None, :]) * g_col[None, :]) @ w_c + b_c, dtype=torch.float32, device=device
            )
            R_cf_tr_t = torch.tensor(R_cf_col[tr_lab], dtype=torch.float32, device=device)
            rng_r = np.random.default_rng(77 + vf)
            best_res_loss, best_res_state, no_imp_r = float("inf"), None, 0
            for _ in range(res_epochs):
                model_reg.train()
                ord_r = sub_tr_r[rng_r.permutation(len(sub_tr_r))]
                for s in range(0, len(ord_r), 32):
                    loc = ord_r[s : s + 32]
                    if len(loc) < 3:
                        continue
                    xb, mb = v6._slice_bags(X_tcga_pad, M_tcga_pad, tr_g[loc], device)
                    yb = y_tr_g_t[loc]
                    opt_res.zero_grad(set_to_none=True)
                    with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                        l_res_b, U_b, _ = model_reg.forward_residual(xb, mask=mb)
                    loss_b = (
                        F.binary_cross_entropy_with_logits(l_reg_tr_cf[loc] + l_res_b.float(), yb, pos_weight=pos_w)
                        + 0.1 * orthogonality_loss(U_b.float(), R_cf_tr_t[loc])
                        + 1e-2 * (model_reg.cls_res.weight**2).sum()
                    )
                    scaler_res.scale(loss_b).backward()
                    scaler_res.unscale_(opt_res)
                    torch.nn.utils.clip_grad_norm_(res_params, 2.0)
                    scaler_res.step(opt_res)
                    scaler_res.update()
                sched_res.step()
                l_res_sub_va = torch.as_tensor(
                    v6.predict_residual_batched(model_reg, X_tcga_pad, M_tcga_pad, tr_g[sub_va_r], device), dtype=torch.float32, device=device
                )
                va_res_loss = float(F.binary_cross_entropy_with_logits(l_reg_tr_cf[sub_va_r] + l_res_sub_va, y_tr_g_t[sub_va_r], pos_weight=pos_w).item())
                if va_res_loss < best_res_loss - 1e-5:
                    best_res_loss, best_res_state, no_imp_r = va_res_loss, {k: v.detach().cpu().clone() for k, v in model_reg.state_dict().items()}, 0
                else:
                    no_imp_r += 1
                    if no_imp_r >= args.patience:
                        break
            if best_res_state is not None:
                model_reg.load_state_dict(best_res_state)
            l_res_va = v6.predict_residual_batched(model_reg, X_tcga_pad, M_tcga_pad, va_g, device)
            l_res_cp = v6.predict_residual_batched(model_reg, X_cp_pad, M_cp_pad, cp_all_idx, device)
            oof[tname]["residual_only"][va_g] = l_res_va
            oof[tname]["combined"][va_g] = l_col_va + l_res_va
            cp_folds[tname]["residual_only"].append(l_res_cp)
            cp_folds[tname]["combined"].append(l_col_cp + l_res_cp)

            if tname == "msi_high":
                lp_tun_cfgs_msi.append({"fold": vf, **cfg_tun})
                fold_tf_weights_msi.append((w_c * g_col).astype(np.float64))
                var_decomp_msi.append(decompose_logit_variance(l_col_va, l_res_va))
                sub_results_msi.append(
                    measured_rna_concept_substitution(
                        R_va_col[va_lab], R_col_all[va_idx][va_lab], y_vec[va_g],
                        w_c, b_c, mu_c, sd_c, g_col, frozen_tfs,
                        r_true_mu=R_col_all[tr_idx][tr_lab].mean(axis=0),
                        r_true_sd=np.maximum(R_col_all[tr_idx][tr_lab].std(axis=0), 1e-6),
                    )
                )
                bundles_msi["collectri_tf_only"].append({"va_global": va_g, "w": w_c, "b": b_c, "mu": mu_c, "sd": sd_c, "gate_mask": g_col, "R_va_pred": R_va_col[va_lab], "R_cp_pred": R_cp_col})
                bundles_msi["random_regulon_cbm"].append({"va_global": va_g, "w": w_r, "b": b_r, "mu": mu_r, "sd": sd_r, "gate_mask": g_rnd, "R_va_pred": R_va_rnd[va_lab], "R_cp_pred": R_cp_rnd})
                bundles_msi["pca_cbm"].append({"va_global": va_g, "w": w_p, "b": b_p, "mu": mu_p, "sd": sd_p, "gate_mask": g_pca, "R_va_pred": R_va_pca[va_lab], "R_cp_pred": R_cp_pca})

                # Unified C=0.25 K-sweep
                for K_sz in (25, 50, 75, 100):
                    gk = (r_in_col[:K_sz] > args.r_gate).astype(np.float32)
                    if gk.sum() < 5:
                        gk = np.zeros(K_sz, dtype=np.float32); gk[np.argsort(r_in_col[:K_sz])[-min(15, K_sz):]] = 1.0
                    wk, bk, muk, sdk = v6.fit_elasticnet_head(R_cf_col[tr_lab, :K_sz], y_vec[tr_g], gk)
                    ksweep_oof[K_sz][va_g] = (((R_va_col[va_lab, :K_sz] - muk[None, :]) / sdk[None, :]) * gk[None, :]) @ wk + bk
                    ksweep_cp[K_sz].append((((R_cp_col[:, :K_sz] - muk[None, :]) / sdk[None, :]) * gk[None, :]) @ wk + bk)
                    ksweep_active[K_sz].append(int(gk.sum()))

                # 3-Seed Patient-Permuted RNA Bottleneck (MSI-H)
                for s in (42, 43, 44):
                    lv_p, lc_p, med_r_p, n_pass_p = m15._fit_permuted_rna_bottleneck(
                        v6, X_tcga_mean_np, X_tcga_std_np, folds, tr_idx, va_idx, R_col_all[tr_idx], y_msi,
                        X_cp_mean_np, X_cp_std_np, r_gate=args.r_gate, seed=s * 10 + vf
                    )
                    perm_oof_msi[s][va_g] = lv_p
                    perm_cp_msi[s].append(lc_p)
                    perm_inner_rs.append(med_r_p)
                    perm_n_pass.append(n_pass_p)

        print(f"  [Part 1] Fold {vf} complete.")

    # =========================================================================
    # PART 2: 3-SEED ENSEMBLED BLACK-BOX ABMIL (MSI-H + Stage III/IV)
    # =========================================================================
    print(f"\n=== PART 2: Multi-Seed Ensembled Black-Box ABMIL (seeds={abmil_seeds}) ===")
    abmil_oof = {t: {s: np.zeros(len(tcga_pids), dtype=np.float64) for s in abmil_seeds} for t in ("msi_high", "stage_advanced")}
    abmil_cp = {t: {s: [] for s in abmil_seeds} for t in ("msi_high", "stage_advanced")}
    for tname, y_vec in [("msi_high", y_msi), ("stage_advanced", y_stg)]:
        for s in abmil_seeds:
            for vf in range(5):
                tr_g = np.where((folds != vf) & (y_vec >= 0))[0]
                va_g = np.where((folds == vf) & (y_vec >= 0))[0]
                _, l_va, l_cp_f = v6.train_blackbox_abmil(
                    X_tcga_pad, M_tcga_pad, tr_g, y_vec[tr_g], va_g, d_in=d_in, device=device,
                    folds_tr=folds[tr_g], X_cp_pad=X_cp_pad, M_cp_pad=M_cp_pad, cp_idx=cp_all_idx,
                    epochs=args.epochs, patience=args.patience, seed=s * 10 + vf,
                )
                abmil_oof[tname][s][va_g] = l_va
                abmil_cp[tname][s].append(l_cp_f)
            m_t = y_vec >= 0
            m_c = m_cp_msi if tname == "msi_high" else m_cp_stg
            y_c = y_cp_msi[m_c] if tname == "msi_high" else y_cp_stg[m_c]
            sz = _label_free_site_zscore(abmil_oof[tname][s][m_t], tss[m_t])
            print(
                f"  [ABMIL {tname} seed={s}] TCGA pooled={roc_auc_score(y_vec[m_t], abmil_oof[tname][s][m_t]):.4f} | "
                f"siteZ={roc_auc_score(y_vec[m_t], sz):.4f} | CPTAC={roc_auc_score(y_c, np.mean(abmil_cp[tname][s], axis=0)[m_c]):.4f}"
            )

    # Seed-averaged ABMIL logits (3-seed reference) + per-seed metrics
    abmil_mean_oof = {t: np.mean([abmil_oof[t][s] for s in abmil_seeds], axis=0) for t in ("msi_high", "stage_advanced")}
    abmil_sitez_oof = {
        t: np.mean([_label_free_site_zscore(abmil_oof[t][s][y_vec >= 0], tss[y_vec >= 0]) for s in abmil_seeds], axis=0)
        for t, y_vec in [("msi_high", y_msi), ("stage_advanced", y_stg)]
    }
    abmil_mean_cp = {t: np.mean([np.mean(abmil_cp[t][s], axis=0) for s in abmil_seeds], axis=0) for t in ("msi_high", "stage_advanced")}

    # Summarize ALL Stage 4 models vs. 3-seed ABMIL reference AND vs. CollecTRI TF-Only!
    stage4_summary: dict[str, Any] = {}
    for tname, y_vec, y_cp_vec, m_t, m_c in [
        ("msi_high", y_msi, y_cp_msi, m_msi, m_cp_msi),
        ("stage_advanced", y_stg, y_cp_stg, m_stg, m_cp_stg),
    ]:
        yt, gt, ft = y_vec[m_t], tss[m_t], folds[m_t]
        yc = y_cp_vec[m_c]
        ref_bb_t = abmil_mean_oof[tname][m_t]
        ref_bb_c = abmil_mean_cp[tname][m_c]
        ref_tf_t = oof[tname]["tf_only"][m_t]
        ref_tf_c = np.mean(cp_folds[tname]["tf_only"], axis=0)[m_c]

        tbl: dict[str, Any] = {}
        for mname in LIN_MODELS:
            st = oof[tname][mname][m_t]
            res_t = _paired_ci(yt, st, ref_bb_t, groups=gt)
            pf = {f"fold_{f}": round(float(roc_auc_score(yt[ft == f], st[ft == f])), 4) for f in range(5)}
            res_t["per_fold_auroc"] = pf
            res_t["mean_fold_auroc"] = round(float(np.mean(list(pf.values()))), 4)
            res_t["excl_fold0_auroc"] = round(float(roc_auc_score(yt[ft != 0], st[ft != 0])), 4)
            res_t["site_z_auroc"] = round(float(roc_auc_score(yt, _label_free_site_zscore(st, gt))), 4)
            res_t["hospital_macro_auroc"] = list(_hospital_macro_auroc(yt, st, gt))
            res_t["paired_vs_tf_only"] = _paired_ci(yt, ref_tf_t, st, groups=gt)

            res_c = None
            if mname in cp_folds[tname]:
                sc_ens = np.mean(cp_folds[tname][mname], axis=0)[m_c]
                res_c = _paired_ci(yc, sc_ens, ref_bb_c, groups=None)
                indiv = [float(roc_auc_score(yc, x[m_c])) for x in cp_folds[tname][mname]]
                res_c["indiv_mean_sd"] = [round(float(np.mean(indiv)), 4), round(float(np.std(indiv)), 4)]
                res_c["indiv_folds"] = [round(x, 4) for x in indiv]
                res_c["paired_vs_tf_only"] = _paired_ci(yc, ref_tf_c, sc_ens, groups=None)
            tbl[mname] = {"tcga": res_t, "cptac": res_c}

        # Add 3-seed ABMIL (raw seed-averaged, per-seed mean+/-SD, AND label-free site-z!)
        bb_t_seeds = [float(roc_auc_score(yt, abmil_oof[tname][s][m_t])) for s in abmil_seeds]
        bb_sz_seeds = [float(roc_auc_score(yt, _label_free_site_zscore(abmil_oof[tname][s][m_t], gt))) for s in abmil_seeds]
        bb_c_seeds = [float(roc_auc_score(yc, np.mean(abmil_cp[tname][s], axis=0)[m_c])) for s in abmil_seeds]
        bb_c_indiv_seeds = [float(np.mean([roc_auc_score(yc, x[m_c]) for x in abmil_cp[tname][s]])) for s in abmil_seeds]

        res_bb_t = _paired_ci(yt, ref_bb_t, ref_bb_t, groups=gt)
        res_bb_t["per_fold_auroc"] = {f"fold_{f}": round(float(roc_auc_score(yt[ft == f], ref_bb_t[ft == f])), 4) for f in range(5)}
        res_bb_t["mean_fold_auroc"] = round(float(np.mean(list(res_bb_t["per_fold_auroc"].values()))), 4)
        res_bb_t["excl_fold0_auroc"] = round(float(roc_auc_score(yt[ft != 0], ref_bb_t[ft != 0])), 4)
        res_bb_t["per_seed_auroc_mean_sd"] = [round(float(np.mean(bb_t_seeds)), 4), round(float(np.std(bb_t_seeds)), 4)]
        res_bb_t["per_seed_aurocs"] = [round(x, 4) for x in bb_t_seeds]
        res_bb_t["hospital_macro_auroc"] = list(_hospital_macro_auroc(yt, ref_bb_t, gt))

        res_bb_c = _paired_ci(yc, ref_bb_c, ref_bb_c, groups=None)
        res_bb_c["per_seed_auroc_mean_sd"] = [round(float(np.mean(bb_c_seeds)), 4), round(float(np.std(bb_c_seeds)), 4)]
        res_bb_c["per_seed_indiv_mean_sd"] = [round(float(np.mean(bb_c_indiv_seeds)), 4), round(float(np.std(bb_c_indiv_seeds)), 4)]
        tbl["blackbox_abmil_3seed_raw"] = {"tcga": res_bb_t, "cptac": res_bb_c}

        res_sz_t = _paired_ci(yt, abmil_sitez_oof[tname], ref_bb_t, groups=gt)
        res_sz_t["per_seed_auroc_mean_sd"] = [round(float(np.mean(bb_sz_seeds)), 4), round(float(np.std(bb_sz_seeds)), 4)]
        res_sz_t["per_seed_aurocs"] = [round(x, 4) for x in bb_sz_seeds]
        res_sz_t["paired_vs_tf_only"] = _paired_ci(yt, ref_tf_t, abmil_sitez_oof[tname], groups=gt)
        tbl["blackbox_abmil_3seed_site_z"] = {"tcga": res_sz_t, "cptac": res_bb_c}

        if tname == "msi_high":
            # Patient-Permuted RNA 3-seed with EXACT paired CI vs 3-seed mean!
            p_t_list = [perm_oof_msi[s][m_t] for s in (42, 43, 44)]
            p_c_list = [np.mean(perm_cp_msi[s], axis=0)[m_c] for s in (42, 43, 44)]
            tbl["patient_permuted_rna_3seed"] = {
                "tcga_paired_vs_tf_only": _paired_ci_multiseed_mean(yt, ref_tf_t, p_t_list, groups=gt),
                "cptac_paired_vs_tf_only": _paired_ci_multiseed_mean(yc, ref_tf_c, p_c_list, groups=None),
                "mean_inner_med_r": round(float(np.mean(perm_inner_rs)), 4),
                "mean_n_pass_r_gate": round(float(np.mean(perm_n_pass)), 2),
            }

        stage4_summary[tname] = tbl

    # Comparative concept ablation across all 3 bottlenecks on exact unified bundles
    ablation_summary = {
        cname: m14._evaluate_cbm_family_and_ablation(cname, bundles_msi[cname], y_msi, y_cp_msi, tss, folds)
        for cname in ("collectri_tf_only", "random_regulon_cbm", "pca_cbm")
    }

    # Fold 0 vs Folds 1-4 TF weight stability correlation (Reviewer 2 ask!)
    w0 = fold_tf_weights_msi[0]
    w_1to4_mean = np.mean(fold_tf_weights_msi[1:], axis=0)
    fold0_vs_1to4_r = pearson_r_np(w0, w_1to4_mean)
    pairwise_w_rs = [pearson_r_np(fold_tf_weights_msi[i], fold_tf_weights_msi[j]) for i in range(5) for j in range(i + 1, 5)]
    fold0_weight_stability = {
        "fold0_vs_folds1to4_mean_r": round(float(fold0_vs_1to4_r), 4),
        "all_10_fold_pairs_mean_sd": [round(float(np.mean(pairwise_w_rs)), 4), round(float(np.std(pairwise_w_rs)), 4)],
        "fold0_top10_overlap_with_folds1to4": int(len(set(np.argsort(-np.abs(w0))[:10]) & set(np.argsort(-np.abs(w_1to4_mean))[:10]))),
    }

    # K-sweep summary
    ksweep_summary = {}
    for K_sz in (25, 50, 75, 100):
        cp_k_ens = np.mean(ksweep_cp[K_sz], axis=0)[m_cp_msi]
        indiv_k = [float(roc_auc_score(y_cp_msi[m_cp_msi], x[m_cp_msi])) for x in ksweep_cp[K_sz]]
        ksweep_summary[f"K_{K_sz}"] = {
            "mean_active_tfs": round(float(np.mean(ksweep_active[K_sz])), 1),
            "tcga_auroc": round(float(roc_auc_score(y_msi[m_msi], ksweep_oof[K_sz][m_msi])), 4),
            "cptac_ens_auroc": round(float(roc_auc_score(y_cp_msi[m_cp_msi], cp_k_ens)), 4),
            "cptac_indiv_mean_sd": [round(float(np.mean(indiv_k)), 4), round(float(np.std(indiv_k)), 4)],
        }

    # =========================================================================
    # PART 3: UNIFIED STAGE 3 AUDIT (NON-DEGENERATE NULLS + COLLEC/RANDOM/PCA COMPARISON)
    # =========================================================================
    print("\n=== PART 3: Unified Stage 3 Audit (Pre-Specified Rule + Non-Degenerate Nulls + CollecTRI vs Random vs PCA) ===")
    rng_s3 = np.random.default_rng(42)
    y_t, g_t, f_t = y_msi[m_msi], tss[m_msi], folds[m_msi]
    clean_bb = abmil_mean_oof["msi_high"][m_msi]
    clean_mlp = oof["msi_high"]["meanpool_mlp"][m_msi]
    clean_tf = oof["msi_high"]["tf_only"][m_msi]
    clean_std = (clean_bb - clean_bb.mean()) / max(clean_bb.std(), 1e-6)
    shortcut_raw = (2.0 * y_t - 1.0) * 1.4 + rng_s3.normal(0.0, 1.0, size=len(y_t))
    shortcut_sig = (shortcut_raw - shortcut_raw.mean()) / max(shortcut_raw.std(), 1e-6)
    random_noise_logits = rng_s3.normal(0.0, 1.0, size=len(y_t))

    # Embedding-space artifacts (Trained Stain Hybrid, Within-Class Artifact Only, Site-Scanner Shift + Noise)
    X_m = X_tcga_mean_np[m_msi].copy()
    embed_sd = float(np.std(X_m))
    v_stain = rng_s3.normal(0.0, 1.0, size=X_m.shape[1]).astype(np.float32); v_stain /= max(float(np.linalg.norm(v_stain)), 1e-8)
    stain_sc = (2.0 * y_t - 1.0) * 0.75 + rng_s3.normal(0.0, 0.65, size=len(y_t))
    X_stain = X_m + (stain_sc[:, None] * (2.5 * embed_sd)) * v_stain[None, :]
    stain_pres, stain_rem = np.zeros(len(y_t)), np.zeros(len(y_t))
    for vf in range(5):
        otr, ova = f_t != vf, f_t == vf
        sc_s = StandardScaler().fit(X_stain[otr])
        cl_s = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=42 + vf).fit(sc_s.transform(X_stain[otr]), y_t[otr])
        stain_pres[ova] = cl_s.decision_function(sc_s.transform(X_stain[ova]))
        stain_rem[ova] = cl_s.decision_function(sc_s.transform(X_m[ova]))

    rng_art = np.random.default_rng(123)
    site_prev = {s: float(y_t[g_t == s].mean()) for s in np.unique(g_t)}
    site_shift = np.array([site_prev[s] for s in g_t], dtype=np.float64)
    site_shift = (site_shift - site_shift.mean()) / max(site_shift.std(), 1e-6) + rng_art.normal(0.0, 0.35, size=len(y_t))
    tech_var = (2.0 * y_t - 1.0) * 0.6 + rng_art.normal(0.0, 1.0, size=len(y_t))
    site_only, within_only = np.zeros(len(y_t)), np.zeros(len(y_t))
    for vf in range(5):
        otr, ova = f_t != vf, f_t == vf
        site_only[ova] = LogisticRegression(C=1.0, class_weight="balanced").fit(site_shift[otr, None], y_t[otr]).decision_function(site_shift[ova, None])
        within_only[ova] = LogisticRegression(C=1.0, class_weight="balanced").fit(tech_var[otr, None], y_t[otr]).decision_function(tech_var[ova, None])

    # OOF RNA-Oracle ceiling
    oracle_logits = np.zeros(len(y_t), dtype=np.float64)
    R_col_m = R_col_true_oof[m_msi]
    for vf in range(5):
        otr, ova = f_t != vf, f_t == vf
        oc = LogisticRegression(C=0.5, max_iter=1000).fit(R_col_m[otr], y_t[otr])
        oracle_logits[ova] = oc.decision_function(R_col_m[ova])

    regimes = {
        "rna_oracle_ceiling": oracle_logits,
        "clean_tf_only_cbm": clean_tf,
        "clean_abmil_3seed": clean_bb,
        "clean_meanpool_mlp": clean_mlp,
        "trained_stain_hybrid_present": stain_pres,
        "trained_stain_hybrid_removed": stain_rem,
        "within_class_artifact_only": within_only,
        "site_scanner_shift_only": site_only,
        "random_noise_null": random_noise_logits,
        "graded_gamma_0.4": 0.6 * clean_std + 0.4 * shortcut_sig,
        "graded_gamma_0.6": 0.4 * clean_std + 0.6 * shortcut_sig,
        "graded_gamma_0.8": 0.2 * clean_std + 0.8 * shortcut_sig,
        "graded_gamma_1.0": shortcut_sig,
        "shortcut_reversed": 0.2 * clean_std - 0.8 * shortcut_sig,
    }
    s3_collectri = evaluate_counterfactual_shortcut_audit(R_col_m, y_t, g_t, logits_by_regime=regimes, C_comp=C_tcga[m_msi], seed=42)
    for k, lg in regimes.items():
        s3_collectri[k]["auroc"] = round(float(roc_auc_score(y_t, lg)), 4)
        s3_collectri[k]["decision"] = _audit_pass_rule(s3_collectri[k])

    # Graded sweep gamma in {0.0 .. 1.0}
    sweep_dict = {f"gamma_{gm:.1f}": (1.0 - gm) * clean_std + gm * shortcut_sig for gm in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)}
    s3_sweep = evaluate_counterfactual_shortcut_audit(R_col_m, y_t, g_t, logits_by_regime=sweep_dict, C_comp=C_tcga[m_msi], seed=42)
    for k, lg in sweep_dict.items():
        s3_sweep[k]["auroc"] = round(float(roc_auc_score(y_t, lg)), 4)
        s3_sweep[k]["decision"] = _audit_pass_rule(s3_sweep[k])

    # Stage 3 Audit Representation Control: Does CollecTRI differ from Random-Regulons or RNA-PCA for auditing?
    audit_key_subset = {
        "clean_abmil_3seed": clean_bb,
        "clean_meanpool_mlp": clean_mlp,
        "trained_stain_hybrid_present": stain_pres,
        "within_class_artifact_only": within_only,
        "site_scanner_shift_only": site_only,
        "graded_gamma_0.8": 0.2 * clean_std + 0.8 * shortcut_sig,
        "random_noise_null": random_noise_logits,
    }
    s3_random_space = evaluate_counterfactual_shortcut_audit(R_rnd_true_oof[m_msi], y_t, g_t, logits_by_regime=audit_key_subset, C_comp=C_tcga[m_msi], seed=42)
    s3_pca_space = evaluate_counterfactual_shortcut_audit(R_pca_true_oof[m_msi], y_t, g_t, logits_by_regime=audit_key_subset, C_comp=C_tcga[m_msi], seed=42)
    for d_sp in (s3_random_space, s3_pca_space):
        for k in d_sp:
            d_sp[k]["decision"] = _audit_pass_rule(d_sp[k])

    # Calibrated Error Dissection (train-fold prevalence-matched + F1 thresholds, cross-fitted RNA centroids)
    err_dissection = {}
    margins_cf_saved = None
    err_mask_abmil_saved = None
    for mlabel, lvec in [("abmil_3seed", clean_bb), ("tf_only_cbm", clean_tf)]:
        for mode in ("train_prevalence_matched", "train_f1"):
            yp = np.zeros_like(y_t)
            margs = np.zeros(len(y_t), dtype=np.float64)
            for vf in range(5):
                tr, va = f_t != vf, f_t == vf
                mu0 = R_col_m[tr][y_t[tr] == 0].mean(axis=0); mu0 /= max(float(np.linalg.norm(mu0)), 1e-12)
                mu1 = R_col_m[tr][y_t[tr] == 1].mean(axis=0); mu1 /= max(float(np.linalg.norm(mu1)), 1e-12)
                Rn = R_col_m[va] / np.maximum(np.linalg.norm(R_col_m[va], axis=1, keepdims=True), 1e-12)
                margs[va] = (2.0 * y_t[va] - 1.0) * (Rn @ mu1 - Rn @ mu0)
                lt, yt_f = lvec[tr], y_t[tr]
                if mode == "train_prevalence_matched":
                    thr = float(np.quantile(lt, 1.0 - float(yt_f.mean())))
                else:
                    best_f1, thr = -1.0, 0.0
                    for c in np.quantile(lt, np.linspace(0.05, 0.95, 91)):
                        p = (lt >= c).astype(int)
                        tp = ((p == 1) & (yt_f == 1)).sum(); fp = ((p == 1) & (yt_f == 0)).sum(); fn = ((p == 0) & (yt_f == 1)).sum()
                        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
                        if f1 > best_f1:
                            best_f1, thr = f1, float(c)
                yp[va] = (lvec[va] >= thr).astype(int)
            em = yp != y_t
            n_err = int(em.sum())
            n_vis = int((margs[em] > 0).sum())
            n_disc = int((margs[em] <= 0).sum())
            err_dissection[f"{mlabel}_{mode}"] = {
                "n_errors": n_err,
                "error_rate_pct": round(100.0 * n_err / len(y_t), 1),
                "fp": int(((yp == 1) & (y_t == 0)).sum()),
                "fn": int(((yp == 0) & (y_t == 1)).sum()),
                "n_visual": n_vis,
                "pct_visual": round(100.0 * n_vis / max(1, n_err), 1),
                "n_discordant": n_disc,
                "pct_discordant": round(100.0 * n_disc / max(1, n_err), 1),
            }
            if mlabel == "abmil_3seed" and mode == "train_prevalence_matched":
                margins_cf_saved = margs
                err_mask_abmil_saved = em

    out_dir = Path(ROOT / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "reference_run_note": "Single frozen float32 Phikon-v2 cache (609 TCGA + 106 CPTAC-2), unified C=0.25 SAGA head, 3-seed ABMIL {42,43,44}.",
        "stage4_unified": stage4_summary,
        "stage4_comparative_ablation": ablation_summary,
        "stage4_ksweep_unified": ksweep_summary,
        "stage4_fold0_weight_stability": fold0_weight_stability,
        "stage4_measured_rna_substitution_folds": [{k: v for k, v in d.items() if k != "per_tf_substitution"} for d in sub_results_msi],
        "stage4_logit_variance_decomp_folds": var_decomp_msi,
        "stage4_nested_cv_probe_configs_msi": lp_tun_cfgs_msi,
        "stage3_unified_collectri": s3_collectri,
        "stage3_unified_sweep": s3_sweep,
        "stage3_audit_space_comparison": {"random_regulons": s3_random_space, "rna_pca": s3_pca_space},
        "stage3_calibrated_error_dissection": err_dissection,
    }
    json_path = out_dir / "unified_stage3_4_reference.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    np.savez_compressed(
        out_dir / "unified_stage3_4_arrays.npz",
        margins_cf=margins_cf_saved,
        err_mask_abmil=err_mask_abmil_saved,
    )
    print(f"\n[DONE] Saved {json_path} and unified_stage3_4_arrays.npz")

    # Compact console print so everything fits cleanly without truncation!
    print("\n=== COMPACT SUMMARY (COPY-PASTE THIS JSON) ===")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
