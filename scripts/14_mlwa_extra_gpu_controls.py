#!/usr/bin/env python3
"""Targeted MLWA Reviewer Controls on GPU (~6 min total using cached .h5 features):

1. Identical Comparative Concept Ablation (k=5, 10, 20) + Weight Concentration (L1/L2)
   + Individual-Fold CPTAC-2 Evaluation across ALL THREE primary C=0.25 bottlenecks:
     - CollecTRI TF-Only CBM
     - Matched Random-Regulon CBM
     - Unsupervised Train-Only RNA-PCA CBM
   PLUS unified C=0.25 K-sweep (K in {25, 50, 75, 100}) on primary CollecTRI CBM.

2. Multi-Seed Site-Disjoint Ensembled Black-Box ABMIL (seeds = 42, 43, 44):
   - Pooled TCGA AUROC/AUPRC, Mean-Fold AUROC, 11-Hospital Macro-AUROC
   - Label-free per-hospital z-recalibrated pooled TCGA AUROC (tests site-calibration hypothesis without test labels!)
   - Zero-shot CPTAC-2 ensemble & single-fold AUROC (mean +/- SD across seeds)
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
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load_v6_module():
    spec = importlib.util.spec_from_file_location("v6_mod", ROOT / "scripts" / "11_run_stages2_3_4_gpu.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _label_free_site_zscore(logits: np.ndarray, tss: np.ndarray, min_site_n: int = 5) -> np.ndarray:
    """Unsupervised per-hospital logit z-standardization (uses zero test labels)."""
    out = logits.astype(np.float64).copy()
    g_mu = float(np.mean(out))
    g_sd = max(float(np.std(out)), 1e-6)
    for s in np.unique(tss):
        idx = np.where(tss == s)[0]
        if len(idx) >= min_site_n:
            sd = float(np.std(out[idx]))
            if sd > 1e-6:
                out[idx] = (out[idx] - float(np.mean(out[idx]))) / sd
            else:
                out[idx] = (out[idx] - g_mu) / g_sd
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


def _evaluate_cbm_family_and_ablation(
    name: str,
    fold_bundles: list[dict[str, Any]],
    y_msi: np.ndarray,
    y_cp_msi: np.ndarray,
    tss: np.ndarray,
    folds: np.ndarray,
) -> dict[str, Any]:
    """Compute unified primary C=0.25 metrics, individual CPTAC folds, L1/L2 concentration, and k=5,10,20 ablation."""
    N = len(y_msi)
    m_all = y_msi >= 0
    m_cp = y_cp_msi >= 0
    base_tcga = np.zeros(N, dtype=np.float64)
    cp_folds = []
    l1_shares = {5: [], 10: [], 20: []}
    l2_shares = {5: [], 10: [], 20: []}
    n_active = []

    for fb in fold_bundles:
        va_g = fb["va_global"]
        w, b, mu, sd, gmask = fb["w"], fb["b"], fb["mu"], fb["sd"], fb["gate_mask"]
        R_va, R_cp = fb["R_va_pred"], fb["R_cp_pred"]
        base_tcga[va_g] = (((R_va - mu[None, :]) / sd[None, :]) * gmask[None, :]) @ w + b
        if R_cp is not None:
            cp_folds.append((((R_cp[m_cp] - mu[None, :]) / sd[None, :]) * gmask[None, :]) @ w + b)
        w_eff = np.abs(w * gmask)
        n_active.append(int(gmask.sum()))
        aw = np.sort(w_eff)[::-1]
        l1_tot = max(float(aw.sum()), 1e-12)
        l2_tot = max(float(np.sqrt(np.sum(aw * aw))), 1e-12)
        for k in (5, 10, 20):
            l1_shares[k].append(float(aw[:k].sum()) / l1_tot)
            l2_shares[k].append(float(np.sqrt(np.sum(aw[:k] ** 2))) / l2_tot)

    base_tcga_auc = float(roc_auc_score(y_msi[m_all], base_tcga[m_all]))
    base_tcga_ap = float(average_precision_score(y_msi[m_all], base_tcga[m_all]))
    per_fold = {
        f"fold_{f}": round(float(roc_auc_score(y_msi[(folds == f) & m_all], base_tcga[(folds == f) & m_all])), 4)
        for f in range(5)
    }
    macro_m, macro_sd, n_h = _hospital_macro_auroc(y_msi[m_all], base_tcga[m_all], tss[m_all])
    site_z_logits = _label_free_site_zscore(base_tcga[m_all], tss[m_all])
    site_z_auc = float(roc_auc_score(y_msi[m_all], site_z_logits))

    cp_ens = np.mean(cp_folds, axis=0)
    base_cp_auc = float(roc_auc_score(y_cp_msi[m_cp], cp_ens))
    cp_indiv = [round(float(roc_auc_score(y_cp_msi[m_cp], lg)), 4) for lg in cp_folds]

    rng = np.random.default_rng(42)
    ablation: dict[str, Any] = {}
    for k_ab in (5, 10, 20):
        ko_top_t = np.zeros(N, dtype=np.float64)
        ko_bot_t = np.zeros(N, dtype=np.float64)
        ko_top_cp, ko_bot_cp = [], []

        for fb in fold_bundles:
            va_g = fb["va_global"]
            w, b, mu, sd, gmask = fb["w"], fb["b"], fb["mu"], fb["sd"], fb["gate_mask"]
            R_va, R_cp = fb["R_va_pred"], fb["R_cp_pred"]
            active_idx = np.where(gmask > 0.5)[0]
            ord_desc = active_idx[np.argsort(-np.abs(w[active_idx]))]
            kk = min(k_ab, len(ord_desc))
            top_idx, bot_idx = ord_desc[:kk], ord_desc[-kk:]

            Xt = ((R_va - mu[None, :]) / sd[None, :]) * gmask[None, :]
            Xc = ((R_cp[m_cp] - mu[None, :]) / sd[None, :]) * gmask[None, :]

            Xt_top = Xt.copy(); Xt_top[:, top_idx] = 0.0
            Xt_bot = Xt.copy(); Xt_bot[:, bot_idx] = 0.0
            Xc_top = Xc.copy(); Xc_top[:, top_idx] = 0.0
            Xc_bot = Xc.copy(); Xc_bot[:, bot_idx] = 0.0

            ko_top_t[va_g] = Xt_top @ w + b
            ko_bot_t[va_g] = Xt_bot @ w + b
            ko_top_cp.append(Xc_top @ w + b)
            ko_bot_cp.append(Xc_bot @ w + b)

        rnd_t_aucs, rnd_c_aucs, rnd_t_dl = [], [], []
        for _ in range(50):
            ko_rt = np.zeros(N, dtype=np.float64)
            ko_rc = []
            for fb in fold_bundles:
                va_g = fb["va_global"]
                w, b, mu, sd, gmask = fb["w"], fb["b"], fb["mu"], fb["sd"], fb["gate_mask"]
                R_va, R_cp = fb["R_va_pred"], fb["R_cp_pred"]
                active_idx = np.where(gmask > 0.5)[0]
                kk = min(k_ab, len(active_idx))
                ridx = rng.choice(active_idx, size=kk, replace=False)
                Xt = ((R_va - mu[None, :]) / sd[None, :]) * gmask[None, :]; Xt[:, ridx] = 0.0
                Xc = ((R_cp[m_cp] - mu[None, :]) / sd[None, :]) * gmask[None, :]; Xc[:, ridx] = 0.0
                ko_rt[va_g] = Xt @ w + b
                ko_rc.append(Xc @ w + b)
            rnd_t_aucs.append(float(roc_auc_score(y_msi[m_all], ko_rt[m_all])))
            rnd_c_aucs.append(float(roc_auc_score(y_cp_msi[m_cp], np.mean(ko_rc, axis=0))))
            rnd_t_dl.append(float(np.median(np.abs(ko_rt[m_all] - base_tcga[m_all]))))

        top_t_auc = float(roc_auc_score(y_msi[m_all], ko_top_t[m_all]))
        bot_t_auc = float(roc_auc_score(y_msi[m_all], ko_bot_t[m_all]))
        top_c_auc = float(roc_auc_score(y_cp_msi[m_cp], np.mean(ko_top_cp, axis=0)))
        bot_c_auc = float(roc_auc_score(y_cp_msi[m_cp], np.mean(ko_bot_cp, axis=0)))
        ablation[f"k_{k_ab}"] = {
            "top_k_tcga_auroc": round(top_t_auc, 4),
            "top_k_tcga_delta": round(top_t_auc - base_tcga_auc, 4),
            "top_k_tcga_med_abs_dlogit": round(float(np.median(np.abs(ko_top_t[m_all] - base_tcga[m_all]))), 4),
            "top_k_cptac_auroc": round(top_c_auc, 4),
            "top_k_cptac_delta": round(top_c_auc - base_cp_auc, 4),
            "random_k_tcga_auroc_mean": round(float(np.mean(rnd_t_aucs)), 4),
            "random_k_tcga_delta_mean": round(float(np.mean(rnd_t_aucs) - base_tcga_auc), 4),
            "random_k_tcga_med_abs_dlogit": round(float(np.mean(rnd_t_dl)), 4),
            "random_k_cptac_auroc_mean": round(float(np.mean(rnd_c_aucs)), 4),
            "random_k_cptac_delta_mean": round(float(np.mean(rnd_c_aucs) - base_cp_auc), 4),
            "bottom_k_tcga_auroc": round(bot_t_auc, 4),
            "bottom_k_cptac_auroc": round(bot_c_auc, 4),
        }

    return {
        "name": name,
        "mean_active_concepts": round(float(np.mean(n_active)), 1),
        "tcga_pooled_auroc": round(base_tcga_auc, 4),
        "tcga_pooled_auprc": round(base_tcga_ap, 4),
        "tcga_per_fold_auroc": per_fold,
        "tcga_mean_fold_auroc": round(float(np.mean(list(per_fold.values()))), 4),
        "tcga_hospital_macro_auroc_mean_sd": [macro_m, macro_sd, n_h],
        "tcga_label_free_site_z_auroc": round(site_z_auc, 4),
        "cptac_ens_auroc": round(base_cp_auc, 4),
        "cptac_indiv_folds": cp_indiv,
        "cptac_indiv_mean_sd": [round(float(np.mean(cp_indiv)), 4), round(float(np.std(cp_indiv)), 4)],
        "weight_concentration": {
            f"top_{k}": {
                "l1_share_pct": round(100.0 * float(np.mean(l1_shares[k])), 1),
                "l2_share_pct": round(100.0 * float(np.mean(l2_shares[k])), 1),
            }
            for k in (5, 10, 20)
        },
        "ablation": ablation,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Targeted MLWA extra GPU controls (comparative ablation + 3-seed ABMIL).")
    parser.add_argument("--tcga-feats", required=True)
    parser.add_argument("--cptac-feats", required=True)
    parser.add_argument("--out-json", default="results/v6_real_results/mlwa_extra_gpu_controls.json")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--max-patches", type=int, default=2000)
    parser.add_argument("--r-gate", type=float, default=0.30)
    parser.add_argument("--abmil-seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    v6 = _load_v6_module()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[EXTRA-CONTROLS] Device={device} | ABMIL seeds={args.abmil_seeds}")

    # Load exact same data as 11_run_stages2_3_4_gpu.py
    tcga_npz = np.load(ROOT / "data/processed/tcga_crc_expr_log2tpm.npz", allow_pickle=False)
    cptac_npz = np.load(ROOT / "data/processed/cptac_crc_expr_log2tpm.npz", allow_pickle=False)
    gene_names = [str(g) for g in tcga_npz["gene_names"]]
    tcga_pids_all = [str(p) for p in tcga_npz["patient_ids"]]
    cptac_pids_all = [str(p) for p in cptac_npz["patient_ids"]]
    tcga_p2i = {p: i for i, p in enumerate(tcga_pids_all)}
    cptac_p2i = {p: i for i, p in enumerate(cptac_pids_all)}

    with (ROOT / "data/splits/tcga_crc_tss_msi_balanced_5fold.csv").open("r", encoding="utf-8") as f:
        split_map = {r["patient_id"]: r for r in csv.DictReader(f)}
    with (ROOT / "data/manifests/cptac_crc_msi_labels.csv").open("r", encoding="utf-8") as f:
        cp_msi_map = {r["patient_id"]: r["msi_high"] for r in csv.DictReader(f)}

    tcga_fdir, cptac_fdir = Path(args.tcga_feats), Path(args.cptac_feats)
    tcga_pids = [p for p in tcga_pids_all if p in split_map and (tcga_fdir / f"{p}.h5").exists()]
    cptac_pids = [p for p in cptac_pids_all if (cptac_fdir / f"{p}.h5").exists()]
    print(f"[DATA] Matched paired H&E+RNA: TCGA={len(tcga_pids)}, CPTAC={len(cptac_pids)}")

    tcga_bags = [v6.load_bag(tcga_fdir / f"{p}.h5", max_patches=args.max_patches, seed=i) for i, p in enumerate(tqdm(tcga_pids, desc="Load TCGA .h5"))]
    cptac_bags = [v6.load_bag(cptac_fdir / f"{p}.h5", max_patches=args.max_patches, seed=i) for i, p in enumerate(tqdm(cptac_pids, desc="Load CPTAC .h5"))]
    d_in = tcga_bags[0].shape[1]

    X_tcga_pad, M_tcga_pad, _, X_tcga_mean_np, X_tcga_std_np = v6.pack_bags_tensor(tcga_bags, device=device, label="TCGA")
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

    folds = np.array([int(split_map[p]["fold"]) for p in tcga_pids])
    tss = np.array([split_map[p]["tss_code"] for p in tcga_pids])
    y_msi = np.array([int(split_map[p]["msi_high"]) if split_map[p]["msi_high"] in ("0", "1") else -1 for p in tcga_pids])
    y_cp_msi = np.array([int(cp_msi_map[p]) if cp_msi_map.get(p) in ("0", "1") else -1 for p in cptac_pids])
    m_all = y_msi >= 0
    m_cp = y_cp_msi >= 0

    prior_tsv = ROOT / "data/prior/collectri_human.tsv"
    frozen_tfs, collectri_net = v6.select_frozen_collectri_panel(gene_names, prior_tsv, k_max=100)

    # =========================================================================
    # PART 1: Unified Primary C=0.25 Comparative Ablation + Single-Fold CPTAC-2
    #         + Unified C=0.25 K-Sweep (CollecTRI, Random-Regulon, RNA-PCA)
    # =========================================================================
    print("\n=== PART 1: Unified Primary C=0.25 Comparative Concept Ablation & K-Sweep ===")
    bundles_by_family: dict[str, list[dict[str, Any]]] = {
        "collectri_tf_only": [],
        "random_regulon_cbm": [],
        "pca_cbm": [],
    }
    k_sweep_bundles: dict[int, list[dict[str, Any]]] = {K: [] for K in (25, 50, 75, 100)}
    lp_tcga = np.zeros(len(tcga_pids), dtype=np.float64)
    lp_cp_folds = []

    for vf in range(5):
        tr_idx = np.where(folds != vf)[0]
        va_idx = np.where(folds == vf)[0]
        tr_lab = np.array([i for i in range(len(tr_idx)) if y_msi[tr_idx[i]] in (0, 1)])
        va_lab = np.array([i for i in range(len(va_idx)) if y_msi[va_idx[i]] in (0, 1)])
        tr_global, va_global = tr_idx[tr_lab], va_idx[va_lab]

        X_combo = np.vstack([X_tcga, X_cptac])
        R_all, _, _, W_f, X_rk_f = v6.score_collectri_rank_ulm(
            X_tcga[tr_idx], X_combo, gene_names, prior_tsv, k_max=100, frozen_tfs=frozen_tfs, net=collectri_net
        )
        R_null_all, R_pca_all = v6.score_random_null_and_pca(X_rk_f, tr_idx, W_f, k_max=100, seed=42 + vf)

        # Direct linear probe (for site-z recalibration & single-fold CPTAC comparison)
        l_lp_va, l_lp_cp = v6.fit_direct_linear_probe(
            X_tcga_mean_np, X_tcga_std_np, tr_global, y_msi[tr_global], va_global, X_cp_mean_np, X_cp_std_np
        )
        lp_tcga[va_global] = l_lp_va
        lp_cp_folds.append(l_lp_cp[m_cp])

        inner_folds = sorted(set(folds[tr_idx].tolist()))
        F_cp = np.hstack([X_cp_mean_np, X_cp_std_np])

        for fam_name, R_target_all in [
            ("collectri_tf_only", R_all),
            ("random_regulon_cbm", R_null_all),
            ("pca_cbm", R_pca_all),
        ]:
            R_tr = R_target_all[tr_idx]
            R_cf = np.zeros_like(R_tr)
            for inf in inner_folds:
                itr_loc = np.where(folds[tr_idx] != inf)[0]
                iva_loc = np.where(folds[tr_idx] == inf)[0]
                r_iva, _, _ = v6.fit_multiscale_ridge_regulons(
                    X_tcga_mean_np, X_tcga_std_np, tr_idx[itr_loc], R_tr[itr_loc], tr_idx[iva_loc]
                )
                R_cf[iva_loc] = r_iva

            r_inner = np.array([v6.pearson_r_np(R_tr[:, k], R_cf[:, k]) for k in range(100)])
            gmask = (r_inner > args.r_gate).astype(np.float32)
            if gmask.sum() < 5:
                top_k = np.argsort(r_inner)[-15:]
                gmask = np.zeros(100, dtype=np.float32)
                gmask[top_k] = 1.0

            R_va_pred, sc, rg = v6.fit_multiscale_ridge_regulons(
                X_tcga_mean_np, X_tcga_std_np, tr_idx, R_tr, va_idx
            )
            R_cp_pred = rg.predict(sc.transform(F_cp)).astype(np.float32)
            w, b, mu, sd = v6.fit_elasticnet_head(R_cf[tr_lab], y_msi[tr_global], gmask)
            bundles_by_family[fam_name].append({
                "va_global": va_global,
                "w": w,
                "b": b,
                "mu": mu,
                "sd": sd,
                "gate_mask": gmask,
                "R_va_pred": R_va_pred[va_lab],
                "R_cp_pred": R_cp_pred,
            })

            # Unified primary C=0.25 K-sweep on CollecTRI (exact same inner cross-fitting!)
            if fam_name == "collectri_tf_only":
                for K_sub in (25, 50, 75, 100):
                    gm_k = (r_inner[:K_sub] > args.r_gate).astype(np.float32)
                    if gm_k.sum() < 5:
                        tk = np.argsort(r_inner[:K_sub])[-min(15, K_sub):]
                        gm_k = np.zeros(K_sub, dtype=np.float32)
                        gm_k[tk] = 1.0
                    wk, bk, muk, sdk = v6.fit_elasticnet_head(R_cf[tr_lab, :K_sub], y_msi[tr_global], gm_k)
                    k_sweep_bundles[K_sub].append({
                        "va_global": va_global,
                        "w": wk,
                        "b": bk,
                        "mu": muk,
                        "sd": sdk,
                        "gate_mask": gm_k,
                        "R_va_pred": R_va_pred[va_lab, :K_sub],
                        "R_cp_pred": R_cp_pred[:, :K_sub],
                    })
        print(f"  [Part 1] Fold {vf} done.")

    comp_ablation = {
        fam: _evaluate_cbm_family_and_ablation(fam, bnd, y_msi, y_cp_msi, tss, folds)
        for fam, bnd in bundles_by_family.items()
    }
    lp_macro_m, lp_macro_sd, lp_nh = _hospital_macro_auroc(y_msi[m_all], lp_tcga[m_all], tss[m_all])
    lp_site_z = float(roc_auc_score(y_msi[m_all], _label_free_site_zscore(lp_tcga[m_all], tss[m_all])))
    lp_cp_indiv = [round(float(roc_auc_score(y_cp_msi[m_cp], lg)), 4) for lg in lp_cp_folds]
    linear_probe_extra = {
        "tcga_pooled_auroc": round(float(roc_auc_score(y_msi[m_all], lp_tcga[m_all])), 4),
        "tcga_hospital_macro_auroc_mean_sd": [lp_macro_m, lp_macro_sd, lp_nh],
        "tcga_label_free_site_z_auroc": round(lp_site_z, 4),
        "cptac_ens_auroc": round(float(roc_auc_score(y_cp_msi[m_cp], np.mean(lp_cp_folds, axis=0))), 4),
        "cptac_indiv_folds": lp_cp_indiv,
        "cptac_indiv_mean_sd": [round(float(np.mean(lp_cp_indiv)), 4), round(float(np.std(lp_cp_indiv)), 4)],
    }

    unified_k_sweep = {}
    for K_sub, bnd in k_sweep_bundles.items():
        ev = _evaluate_cbm_family_and_ablation(f"collectri_K{K_sub}", bnd, y_msi, y_cp_msi, tss, folds)
        unified_k_sweep[f"K_{K_sub}"] = {
            "mean_active_concepts": ev["mean_active_concepts"],
            "tcga_pooled_auroc": ev["tcga_pooled_auroc"],
            "tcga_mean_fold_auroc": ev["tcga_mean_fold_auroc"],
            "cptac_ens_auroc": ev["cptac_ens_auroc"],
            "cptac_indiv_folds": ev["cptac_indiv_folds"],
            "cptac_indiv_mean_sd": ev["cptac_indiv_mean_sd"],
        }

    # =========================================================================
    # PART 2: Multi-Seed Site-Disjoint Ensembled Black-Box ABMIL (seeds 42,43,44)
    #         + Label-Free Per-Hospital Recalibration Sensitivity
    # =========================================================================
    print(f"\n=== PART 2: Multi-Seed Ensembled Black-Box ABMIL (seeds={args.abmil_seeds}) ===")
    abmil_per_seed: dict[str, Any] = {}
    for base_seed in args.abmil_seeds:
        bb_tcga = np.zeros(len(tcga_pids), dtype=np.float64)
        bb_cp_folds = []
        for vf in range(5):
            tr_idx = np.where(folds != vf)[0]
            va_idx = np.where(folds == vf)[0]
            tr_lab = np.array([i for i in range(len(tr_idx)) if y_msi[tr_idx[i]] in (0, 1)])
            va_lab = np.array([i for i in range(len(va_idx)) if y_msi[va_idx[i]] in (0, 1)])
            tr_global, va_global = tr_idx[tr_lab], va_idx[va_lab]
            # Exact seed convention of 11_run_stages2_3_4_gpu.py when base_seed == 42!
            fold_seed = base_seed + 100 * vf + 11 if base_seed != 42 else (100 * vf + 11)
            _, va_lg, cp_lg = v6.train_blackbox_abmil(
                X_tcga_pad,
                M_tcga_pad,
                tr_global,
                y_msi[tr_global],
                va_global,
                d_in=d_in,
                device=device,
                folds_tr=folds[tr_global],
                X_cp_pad=X_cp_pad,
                M_cp_pad=M_cp_pad,
                cp_idx=cp_all_idx,
                epochs=args.epochs,
                patience=args.patience,
                seed=fold_seed,
            )
            bb_tcga[va_global] = va_lg
            bb_cp_folds.append(cp_lg[m_cp])

        t_auc = float(roc_auc_score(y_msi[m_all], bb_tcga[m_all]))
        t_ap = float(average_precision_score(y_msi[m_all], bb_tcga[m_all]))
        pf = {f"fold_{f}": round(float(roc_auc_score(y_msi[(folds == f) & m_all], bb_tcga[(folds == f) & m_all])), 4) for f in range(5)}
        mf = float(np.mean(list(pf.values())))
        mac_m, mac_sd, nh = _hospital_macro_auroc(y_msi[m_all], bb_tcga[m_all], tss[m_all])
        sz_auc = float(roc_auc_score(y_msi[m_all], _label_free_site_zscore(bb_tcga[m_all], tss[m_all])))
        cp_ens_auc = float(roc_auc_score(y_cp_msi[m_cp], np.mean(bb_cp_folds, axis=0)))
        cp_ens_ap = float(average_precision_score(y_cp_msi[m_cp], np.mean(bb_cp_folds, axis=0)))
        cp_indiv = [round(float(roc_auc_score(y_cp_msi[m_cp], lg)), 4) for lg in bb_cp_folds]

        abmil_per_seed[f"seed_{base_seed}"] = {
            "tcga_pooled_auroc": round(t_auc, 4),
            "tcga_pooled_auprc": round(t_ap, 4),
            "tcga_mean_fold_auroc": round(mf, 4),
            "tcga_per_fold_auroc": pf,
            "tcga_hospital_macro_auroc_mean_sd": [mac_m, mac_sd, nh],
            "tcga_label_free_site_z_auroc": round(sz_auc, 4),
            "cptac_ens_auroc": round(cp_ens_auc, 4),
            "cptac_ens_auprc": round(cp_ens_ap, 4),
            "cptac_indiv_folds": cp_indiv,
            "cptac_indiv_mean_sd": [round(float(np.mean(cp_indiv)), 4), round(float(np.std(cp_indiv)), 4)],
        }
        print(
            f"  [ABMIL seed={base_seed}] TCGA pooled={t_auc:.4f} | meanF={mf:.4f} | "
            f"macroH={mac_m:.4f} | siteZ={sz_auc:.4f} | CPTAC={cp_ens_auc:.4f} (indiv {np.mean(cp_indiv):.4f})"
        )

    agg_keys = [
        "tcga_pooled_auroc",
        "tcga_pooled_auprc",
        "tcga_mean_fold_auroc",
        "tcga_label_free_site_z_auroc",
        "cptac_ens_auroc",
        "cptac_ens_auprc",
    ]
    abmil_summary = {
        k: {
            "mean": round(float(np.mean([d[k] for d in abmil_per_seed.values()])), 4),
            "sd": round(float(np.std([d[k] for d in abmil_per_seed.values()])), 4),
        }
        for k in agg_keys
    }
    abmil_summary["tcga_hospital_macro_auroc"] = {
        "mean": round(float(np.mean([d["tcga_hospital_macro_auroc_mean_sd"][0] for d in abmil_per_seed.values()])), 4),
        "sd": round(float(np.std([d["tcga_hospital_macro_auroc_mean_sd"][0] for d in abmil_per_seed.values()])), 4),
    }

    out = {
        "primary_config": "C=0.25 SAGA balanced ElasticNet (identical to Table 7)",
        "comparative_cbm_ablation_and_cptac": comp_ablation,
        "linear_probe_extra": linear_probe_extra,
        "unified_C025_K_sweep": unified_k_sweep,
        "abmil_multiseed": {
            "seeds": args.abmil_seeds,
            "per_seed": abmil_per_seed,
            "summary_mean_sd": abmil_summary,
        },
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n================ MLWA EXTRA GPU CONTROLS JSON ================")
    print(json.dumps(out, indent=2))
    print(f"\n[DONE] Saved to {out_path}")


if __name__ == "__main__":
    main()
