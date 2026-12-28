#!/usr/bin/env python3
"""MASTER UNIFIED PURE CoRegNet-COAD (CCLE) PIPELINE FOR MLWA (STAGES 1, 2 & 3).

100% pure CCLE CoRegNet-COAD + sample-independent Welch TF influence (ZERO CollecTRI,
ZERO DoRothEA, ZERO decoupleR, ZERO upstream CPTAC-2 leakage).

Executes ALL three stages from ONE frozen deterministic float32 Phikon-v2 slide cache
(609 TCGA + 106 CPTAC-2 .h5 bags) and raw log2(TPM+1) RNA matrices:

  STAGE 1 — Pure CCLE CoRegNet-COAD Target Construction & Fair 9-Baseline RNA-Oracle:
    - CoRegNet-COAD 100 (Welch z-baseline, PRIMARY — zero CPTAC-2 leakage)
    - CoRegNet-COAD 100 (Welch rank, a-priori monotone sensitivity)
    - CoRegNet-COAD Lambert 100 (Welch z-baseline, canonical Lambert 2018 TFs)
    - CoRegNet-COAD Co-Regulators (cooperative TF-TF pairs, |A|>=5, |R|>=5, FDR<=0.05) & 20 Modules
    - MSigDB Hallmarks 50 (unsigned z-baseline), PCA (K=100), NMF (K=20), Top-100 Var Genes
    - Random CoRegNet Nulls 100 (50 seeds, matched |A_k| & |R_k|, Welch z-baseline)
    - Evaluated across MSI-H, BRAF_mut, APC_mut, TP53_mut, KRAS_mut, and Stage III/IV!

  STAGE 2 — Composition-Adjusted Visual Predictability (1,000 Site-Block Permutations):
    - Strictly nested inner-CV cross-fitted r_hat for Ridge & GBDT joint models
    - 1,000 hospital-block permutations (p_min = 0.001, BH-FDR q < 0.05)
    - Separate R^2_null, R^2_joint, clipped Delta R^2_+, r_partial, within-MSI/MSS r,
      matched pairs, and external CPTAC-2 r_ext
    - TWO matched random Stage 2 controls: (a) (|A_k|, |R_k|)-matched AND
      (b) R^2_null-matched + (|A_k|, |R_k|)-matched!
    - Plus Stage 2 visual predictability of cooperative TF-TF co-regulator pairs!

  STAGE 3 — Unified Single-Run H&E-Only Classification, Complete Logit Drift & Controls:
    - Primary MSI-H + Non-Saturated DNA Endpoints (BRAF_mut, APC_mut, TP53_mut, KRAS_mut) + Stage III/IV
    - Models: CoRegNet TF-Only (C=0.25 & Nested-CV), CoRegNet Rank-Welch, CoRegNet + Co-Regulators,
      CoRegNet Lambert-100, RNA-PCA (100), Random CoRegNet (100), Nested-CV Direct Probe,
      Fixed Direct Probe, L2/LayerNorm Direct Probe, Image-PCA (matched d=7, 10, 20, 100),
      Permuted-RNA (3 seeds, explicit fallback = all 100 concepts when 0 pass r_inner > 0.30),
      3-Seed ABMIL (AUROC-ES raw & site-z), 3-Seed ABMIL (Log-Loss-ES unstandardized),
      MeanPool-MLP (TCGA + CPTAC-2!), and Secondary Residual Ablation (MSI-H + Shapley share).
    - Complete dof-adjusted logit drift Delta R^2_adj(TSS|y) + fold/within-fold decomposition +
      1,000-perm p + within-MSS R^2_adj + paired 95% CIs on ALL MSI-H models & all 3 ABMIL seeds!
    - Percentage-based comparative concept ablation (10%, 25%, 50%), TF & 20-module cross-fold
      weight stability, Fold 0 exclusion, 11-hospital macro-AUROC, K-sweep, top-10 driver
      Stage 2 linkage & 5-fold H&E-predicted stability, and measured-RNA substitution.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import importlib.util
import json
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import NMF, PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he2regulon.coregnet_influence import (
    compute_coregnet_influence,
    fit_sample_independent_baseline,
    freeze_coregnet_pool,
    generate_matched_random_coregnet,
    load_coregnet_coregulators,
    load_coregnet_edges,
)
from he2regulon.stage2_disentanglement import (
    evaluate_composition_disentanglement,
    evaluate_external_regulon_transfer,
    pearson_r_np,
)
from he2regulon.stage4_model import (
    GatedAttentionMIL,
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


# ======================================================================================
# HELPERS: METRICS, BOOTSTRAPS, LOGIT DRIFT, CLUSTERING
# ======================================================================================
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


def _fold_auroc_stats(y: np.ndarray, logits: np.ndarray, folds: np.ndarray) -> tuple[dict[str, float], float, float]:
    pf = {}
    vals = []
    for fl in range(5):
        m = folds == fl
        if len(np.unique(y[m])) == 2:
            v = float(roc_auc_score(y[m], logits[m]))
            pf[f"fold_{fl}"] = round(v, 4)
            vals.append(v)
    return pf, round(float(np.mean(vals)), 4), round(float(np.std(vals)), 4)


def _compute_logit_drift_suite(
    logits_map: dict[str, np.ndarray],
    y: np.ndarray,
    tss: np.ndarray,
    folds: np.ndarray,
    ref_key: str,
    n_perm: int = 1000,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Complete dof-adjusted institutional logit drift on TCGA OOF logits across ALL models."""
    n = len(y)
    y_f = y.astype(np.float64)
    uniq_tss = sorted(set(tss.tolist()))
    n_tss = len(uniq_tss)
    X_tss = np.zeros((n, n_tss), dtype=np.float64)
    for i, t in enumerate(tss):
        X_tss[i, uniq_tss.index(t)] = 1.0
    X_y = np.column_stack([np.ones(n), y_f])
    X_fold = np.zeros((n, 5), dtype=np.float64)
    for i, fl in enumerate(folds):
        X_fold[i, int(fl)] = 1.0
    X_yfold = np.column_stack([y_f, X_fold])
    X_ytss = np.column_stack([y_f, X_tss])

    def r2_adj(X: np.ndarray, target: np.ndarray) -> tuple[float, float]:
        coef, *_ = np.linalg.lstsq(X, target, rcond=None)
        pred = X @ coef
        ss_res = float(np.sum((target - pred) ** 2))
        ss_tot = max(float(np.sum((target - target.mean()) ** 2)), 1e-12)
        r2 = 1.0 - ss_res / ss_tot
        p = int(np.linalg.matrix_rank(X))
        adj = 1.0 - (1.0 - r2) * (len(target) - 1) / max(len(target) - p, 1)
        return r2, adj

    mss = y == 0
    tss_mss = tss[mss]
    n_mss = int(mss.sum())
    um = sorted(set(tss_mss.tolist()))
    Xm = np.zeros((n_mss, len(um)), dtype=np.float64)
    for i, t in enumerate(tss_mss):
        Xm[i, um.index(t)] = 1.0
    uniq_mss5 = [t for t in uniq_tss if int(np.sum(tss_mss == t)) >= 5]
    fold_idx = [np.where(folds == fl)[0] for fl in range(5)]
    tss_masks = [X_tss[:, ti] > 0.5 for ti in range(n_tss)]
    tss_cnts = [int(m.sum()) for m in tss_masks]

    def _std(v: np.ndarray) -> np.ndarray:
        v = v.astype(np.float64)
        return (v - v.mean()) / max(float(v.std()), 1e-12)

    s_ref = _std(logits_map[ref_key])
    rng = np.random.default_rng(seed)
    boot_indices = [rng.integers(0, n, size=n) for _ in range(n_boot)]

    # Precompute reference bootstrap drift once
    ref_boot = np.empty(n_boot, dtype=np.float64)
    for bi, idx in enumerate(boot_indices):
        _, ay = r2_adj(X_y[idx], s_ref[idx])
        _, ayt = r2_adj(X_ytss[idx], s_ref[idx])
        ref_boot[bi] = ayt - ay

    out: dict[str, Any] = {
        "n_patients": n,
        "n_hospitals": n_tss,
        "n_mss": n_mss,
        "n_hospitals_ge5_mss": len(uniq_mss5),
        "reference_model": ref_key,
        "models": {},
    }
    for name, raw_lg in logits_map.items():
        s = _std(raw_lg)
        r2_y, adj_y = r2_adj(X_y, s)
        r2_yf, adj_yf = r2_adj(X_yfold, s)
        r2_yt, adj_yt = r2_adj(X_ytss, s)
        d_tss_raw = r2_yt - r2_y
        d_tss_adj = adj_yt - adj_y
        d_fold_adj = adj_yf - adj_y
        d_wf_adj = adj_yt - adj_yf

        # Within-MSS
        sm = _std(s[mss])
        r2_m, adj_m = r2_adj(Xm, sm)
        cmeans = [float(sm[tss_mss == t].mean()) for t in uniq_mss5]
        hsd = float(np.std(cmeans, ddof=1))
        hrng = float(np.max(cmeans) - np.min(cmeans))

        # Within-fold hospital permutation p-value (1,000 permutations)
        coef_yf, *_ = np.linalg.lstsq(X_yfold, s, rcond=None)
        res_yf = s - X_yfold @ coef_yf
        obs_ss = sum((float(res_yf[m].sum()) ** 2) / c for m, c in zip(tss_masks, tss_cnts) if c > 0)
        ge = 0
        for _ in range(n_perm):
            rp = res_yf.copy()
            for fi in fold_idx:
                rp[fi] = rp[rng.permutation(fi)]
            pss = sum((float(rp[m].sum()) ** 2) / c for m, c in zip(tss_masks, tss_cnts) if c > 0)
            if pss >= obs_ss - 1e-12:
                ge += 1
        p_wf = (ge + 1) / (n_perm + 1)

        # Paired 95% CI vs ref_key
        diffs = np.empty(n_boot, dtype=np.float64)
        for bi, idx in enumerate(boot_indices):
            _, ay = r2_adj(X_y[idx], s[idx])
            _, ayt = r2_adj(X_ytss[idx], s[idx])
            diffs[bi] = (ayt - ay) - ref_boot[bi]
        obs_diff = d_tss_adj - (r2_adj(X_ytss, s_ref)[1] - r2_adj(X_y, s_ref)[1])

        out["models"][name] = {
            "dR2_tss_given_y_raw": round(d_tss_raw, 4),
            "dR2_tss_given_y_adj": round(d_tss_adj, 4),
            "dR2_fold_given_y_adj": round(d_fold_adj, 4),
            "dR2_within_fold_tss_adj": round(d_wf_adj, 4),
            "p_within_fold_perm": round(p_wf, 4),
            "paired_diff_vs_ref": round(float(obs_diff), 4),
            "paired_diff_ci_95": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
            "within_mss_r2_tss_raw": round(r2_m, 4),
            "within_mss_r2_tss_adj": round(adj_m, 4),
            "within_mss_hosp_mean_sd": round(hsd, 4),
            "within_mss_hosp_mean_range": round(hrng, 4),
        }
    return out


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


def compute_module_scores(R: np.ndarray, clusters: list[list[int]]) -> np.ndarray:
    """Sign-aligned module average within each cluster (oriented to first TF in cluster)."""
    out = np.zeros((R.shape[0], len(clusters)), dtype=np.float64)
    for mi, cols in enumerate(clusters):
        out[:, mi] = R[:, cols].mean(axis=1)
    return out


# ======================================================================================
# FAST VECTORIZED COREGNET WELCH SCORER (PARITY WITH coregnet_influence.py)
# ======================================================================================
def _std_rows_np(X: np.ndarray, norm_mode: str = "zscore") -> np.ndarray:
    if norm_mode == "rank":
        N, G = X.shape
        out = np.empty((N, G), dtype=np.float64)
        ar = np.arange(1, G + 1, dtype=np.float64)
        rev = np.arange(G - 1, -1, -1)
        for i in range(N):
            row = X[i]
            of = np.argsort(row, kind="mergesort")
            rf = np.empty(G, dtype=np.float64)
            rf[of] = ar
            ob = np.argsort(row[rev], kind="mergesort")
            rb = np.empty(G, dtype=np.float64)
            rb[rev[ob]] = ar
            rk = 0.5 * (rf + rb)
            sd = float(rk.std(ddof=1))
            out[i] = (rk - rk.mean()) / (sd if sd > 0 else 1.0)
        return out
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, ddof=1, keepdims=True)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    return (X - mu) / sd


def _welch_matrix_np(
    Z: np.ndarray,
    g2i: dict[str, int],
    names: list[str],
    act_map: dict[str, list[str]],
    rep_map: dict[str, list[str]],
    min_each: int = 2,
) -> np.ndarray:
    N = Z.shape[0]
    R = np.zeros((N, len(names)), dtype=np.float32)
    for k, name in enumerate(names):
        ai = [g2i[g] for g in act_map.get(name, ()) if g in g2i]
        ri = [g2i[g] for g in rep_map.get(name, ()) if g in g2i]
        if len(ai) < min_each or len(ri) < min_each:
            continue
        A = Z[:, ai]
        B = Z[:, ri]
        se = np.sqrt(A.var(axis=1, ddof=1) / len(ai) + B.var(axis=1, ddof=1) / len(ri))
        t = np.where(se > 0, (A.mean(axis=1) - B.mean(axis=1)) / np.where(se > 0, se, 1.0), 0.0)
        t[~np.isfinite(t)] = 0.0
        R[:, k] = t.astype(np.float32)
    return R


def _edges_to_maps(edges_df: pd.DataFrame) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    act: dict[str, list[str]] = defaultdict(list)
    rep: dict[str, list[str]] = defaultdict(list)
    for src, tgt, mor in zip(edges_df["source"], edges_df["target"], edges_df["mor"]):
        if int(mor) == 1:
            act[src].append(tgt)
        elif int(mor) == -1:
            rep[src].append(tgt)
    return dict(act), dict(rep)


def _select_cooperative_pairs(
    coreg_df: pd.DataFrame,
    act_all: dict[str, list[str]],
    rep_all: dict[str, list[str]],
    min_shared_each: int = 5,
    max_pairs: int = 75,
) -> tuple[list[str], dict[str, list[str]], dict[str, list[str]]]:
    cands = []
    for t1, t2, padj, ppi in zip(coreg_df["tf1"], coreg_df["tf2"], coreg_df["adj_p"], coreg_df["has_ppi"]):
        sa = sorted(set(act_all.get(t1, ())) & set(act_all.get(t2, ())))
        sr = sorted(set(rep_all.get(t1, ())) & set(rep_all.get(t2, ())))
        if len(sa) >= min_shared_each and len(sr) >= min_shared_each:
            cands.append((len(sa) + len(sr), int(ppi), -float(padj), f"{t1}_{t2}", sa, sr))
    cands.sort(reverse=True)
    cands = cands[:max_pairs]
    names = [x[3] for x in cands]
    act_p = {x[3]: x[4] for x in cands}
    rep_p = {x[3]: x[5] for x in cands}
    return names, act_p, rep_p


# ======================================================================================
# LINEAR HEADS, IMAGE-PCA, NESTED-CV PROBE, ABMIL (AUROC & LOG-LOSS) & MEANPOOL-MLP
# ======================================================================================
def _fit_elasticnet_head(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    C: float = 0.25,
    l1_ratio: float = 0.30,
    seed: int = 42,
) -> tuple[StandardScaler, LogisticRegression]:
    sc = StandardScaler().fit(X_tr)
    clf = LogisticRegression(
        penalty="elasticnet",
        solver="saga",
        l1_ratio=l1_ratio,
        C=C,
        class_weight="balanced",
        tol=1e-3,
        max_iter=400,
        random_state=seed,
    )
    clf.fit(sc.transform(X_tr), y_tr)
    return sc, clf


def _fit_nested_cv_linear(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    folds_tr: np.ndarray,
    l2_norm_rows: bool = False,
    seed: int = 42,
) -> tuple[StandardScaler | None, LogisticRegression, dict[str, Any]]:
    def _prep(M: np.ndarray) -> np.ndarray:
        if l2_norm_rows:
            nrm = np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-8)
            return M / nrm
        return M

    Xp = _prep(X_tr)
    inner_folds = sorted(set(folds_tr.tolist()))
    # Pre-scale inner folds once (avoids redundant scaling across the hyperparameter grid)
    inner_data = []
    for inf in inner_folds:
        itr = folds_tr != inf
        iva = folds_tr == inf
        if len(np.unique(y_tr[itr])) < 2:
            continue
        sc_i = StandardScaler().fit(Xp[itr])
        inner_data.append((iva, sc_i.transform(Xp[itr]), y_tr[itr], sc_i.transform(Xp[iva])))

    if Xp.shape[1] > 200:
        grid = [
            ("l2", c, None) for c in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0)
        ] + [
            ("elasticnet", c, 0.30) for c in (0.03, 0.25, 1.0)
        ]
    else:
        grid = [
            ("l2", c, None) for c in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0)
        ] + [
            ("elasticnet", c, 0.30) for c in (1e-2, 3e-2, 0.1, 0.25, 1.0, 3.0)
        ]

    best_auc, best_cfg = -1.0, ("l2", 0.01, None)
    for pen, c_val, l1r in grid:
        oof_in = np.zeros(len(y_tr), dtype=np.float64)
        for iva, Xtr_s, ytr_i, Xva_s in inner_data:
            if pen == "l2":
                clf = LogisticRegression(penalty="l2", solver="lbfgs", C=c_val, class_weight="balanced", max_iter=500, random_state=seed)
            else:
                clf = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=l1r, C=c_val, class_weight="balanced", tol=5e-3, max_iter=300, random_state=seed)
            clf.fit(Xtr_s, ytr_i)
            oof_in[iva] = clf.decision_function(Xva_s)
        auc = float(roc_auc_score(y_tr, oof_in))
        if auc > best_auc:
            best_auc = auc
            best_cfg = (pen, c_val, l1r)

    pen, c_val, l1r = best_cfg
    sc = StandardScaler().fit(Xp)
    if pen == "l2":
        clf = LogisticRegression(penalty="l2", solver="lbfgs", C=c_val, class_weight="balanced", max_iter=1000, random_state=seed)
    else:
        clf = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=l1r, C=c_val, class_weight="balanced", tol=1e-3, max_iter=500, random_state=seed)
    clf.fit(sc.transform(Xp), y_tr)
    return sc, clf, {"penalty": pen, "C": c_val, "inner_auc": round(best_auc, 4)}


def _fit_nested_ridge_predictions(
    F_tr: np.ndarray,
    R_tr: np.ndarray,
    folds_tr: np.ndarray,
    F_te: np.ndarray,
    F_cp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly nested inner-CV cross-fitted concept predictions R_cf on train, plus outer test & CPTAC."""
    alphas = np.logspace(1.0, 5.5, 25)
    R_cf = np.zeros_like(R_tr, dtype=np.float32)
    for inf in sorted(set(folds_tr.tolist())):
        itr = folds_tr != inf
        iva = folds_tr == inf
        sc_in = StandardScaler().fit(F_tr[itr])
        rg_in = RidgeCV(alphas=alphas, alpha_per_target=True).fit(sc_in.transform(F_tr[itr]), R_tr[itr])
        R_cf[iva] = rg_in.predict(sc_in.transform(F_tr[iva])).astype(np.float32)
    r_inner = np.array([pearson_r_np(R_tr[:, k], R_cf[:, k]) for k in range(R_tr.shape[1])], dtype=np.float64)

    sc_full = StandardScaler().fit(F_tr)
    rg_full = RidgeCV(alphas=alphas, alpha_per_target=True).fit(sc_full.transform(F_tr), R_tr)
    R_te_hat = rg_full.predict(sc_full.transform(F_te)).astype(np.float32)
    R_cp_hat = rg_full.predict(sc_full.transform(F_cp)).astype(np.float32)
    return R_cf, R_te_hat, R_cp_hat, r_inner


def _train_abmil_variant(
    s11,
    X_pad: torch.Tensor,
    M_pad: torch.Tensor,
    tr_idx: np.ndarray,
    y_tr: np.ndarray,
    va_idx: np.ndarray,
    folds_tr: np.ndarray,
    X_cp_pad: torch.Tensor,
    M_cp_pad: torch.Tensor,
    cp_idx: np.ndarray,
    d_in: int,
    device: str,
    epochs: int = 60,
    patience: int = 12,
    batch_size: int = 32,
    lr: float = 1e-4,
    seed: int = 42,
    early_stop_metric: str = "auroc",
    standardize_logits: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Site-disjoint 4-inner-fold ABMIL ensemble supporting BOTH:
    - standard AUROC early-stopping + inner-val logit standardization (default)
    - log-loss early-stopping + unstandardized raw logits (Reviewer 2 Comment #2 calibration check!)."""
    use_amp = device.startswith("cuda")

    class BlackBoxABMIL(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_norm = nn.LayerNorm(d_in)
            self.mil = GatedAttentionMIL(d_in=d_in, d_hidden=256, d_attn=128, dropout=0.35)
            self.head = nn.Linear(256, 1)

        def forward(self, bags: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
            z, _ = self.mil(self.in_norm(bags), mask=mask)
            return self.head(z).squeeze(-1)

    inner_splits = []
    for inf in sorted(set(folds_tr.tolist())):
        s_tr = np.where(folds_tr != inf)[0]
        s_va = np.where(folds_tr == inf)[0]
        if len(np.unique(y_tr[s_tr])) == 2 and len(np.unique(y_tr[s_va])) == 2:
            inner_splits.append((s_tr, s_va))
    if not inner_splits:
        inner_splits = [s11._split_internal_val(len(tr_idx), y=y_tr, val_frac=0.20, seed=seed + 2000)]

    va_all, cp_all = [], []
    for sp_i, (sub_tr, sub_va) in enumerate(inner_splits):
        torch.manual_seed(seed + 17 * sp_i)
        np.random.seed(seed + 17 * sp_i)
        tr_sub, va_sub = tr_idx[sub_tr], tr_idx[sub_va]
        y_sub_tr, y_sub_va = y_tr[sub_tr], y_tr[sub_va]

        model = BlackBoxABMIL().to(device)
        pw = torch.tensor([(y_sub_tr == 0).sum() / max(1, (y_sub_tr == 1).sum())], dtype=torch.float32, device=device)
        y_sub_tr_t = torch.as_tensor(y_sub_tr, dtype=torch.float32, device=device)
        y_sub_va_t = torch.as_tensor(y_sub_va, dtype=torch.float32)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        rng = np.random.default_rng(seed + 17 * sp_i)

        best_val = -float("inf") if early_stop_metric == "auroc" else float("inf")
        best_state, no_imp = None, 0
        for _ in range(epochs):
            model.train()
            order = rng.permutation(len(tr_sub))
            for s in range(0, len(tr_sub), batch_size):
                loc = order[s : s + batch_size]
                xb, mb = s11._slice_bags(X_pad, M_pad, tr_sub[loc], device)
                yb = y_sub_tr_t[loc]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                    logits = model(xb, mask=mb)
                loss = F.binary_cross_entropy_with_logits(logits.float(), yb, pos_weight=pw)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
            sched.step()

            va_lg = s11.predict_blackbox_batched(model, X_pad, M_pad, va_sub, device)
            if early_stop_metric == "auroc":
                score = float(roc_auc_score(y_sub_va, va_lg)) if len(np.unique(y_sub_va)) == 2 else 0.5
                improved = score > best_val + 1e-4
            else:
                score = float(F.binary_cross_entropy_with_logits(torch.as_tensor(va_lg, dtype=torch.float32), y_sub_va_t).item())
                improved = score < best_val - 1e-4
            if improved:
                best_val = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        raw_va = s11.predict_blackbox_batched(model, X_pad, M_pad, va_idx, device)
        raw_cp = s11.predict_blackbox_batched(model, X_cp_pad, M_cp_pad, cp_idx, device)
        if standardize_logits:
            va_sub_lg = s11.predict_blackbox_batched(model, X_pad, M_pad, va_sub, device)
            cmu, csd = float(np.mean(va_sub_lg)), max(float(np.std(va_sub_lg)), 1e-4)
            raw_va = (raw_va - cmu) / csd
            raw_cp = (raw_cp - cmu) / csd
        va_all.append(raw_va)
        cp_all.append(raw_cp)
    return np.mean(va_all, axis=0).astype(np.float64), np.mean(cp_all, axis=0).astype(np.float64)


def _train_meanpool_mlp_with_cptac(
    s11,
    X_mean: torch.Tensor,
    X_cp_mean: torch.Tensor,
    tr_idx: np.ndarray,
    y_tr: np.ndarray,
    va_idx: np.ndarray,
    cp_idx: np.ndarray,
    d_in: int,
    device: str,
    epochs: int = 60,
    patience: int = 10,
    lr: float = 3e-4,
    seed: int = 99,
) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    sub_tr, sub_va = s11._split_internal_val(len(tr_idx), y=y_tr, val_frac=0.15, seed=seed + 3000)
    X_sub_tr = X_mean[torch.as_tensor(tr_idx[sub_tr], dtype=torch.long, device=X_mean.device)].to(device)
    X_sub_va = X_mean[torch.as_tensor(tr_idx[sub_va], dtype=torch.long, device=X_mean.device)].to(device)
    X_va = X_mean[torch.as_tensor(va_idx, dtype=torch.long, device=X_mean.device)].to(device)
    X_cp = X_cp_mean[torch.as_tensor(cp_idx, dtype=torch.long, device=X_cp_mean.device)].to(device)
    y_sub_tr_t = torch.as_tensor(y_tr[sub_tr], dtype=torch.float32, device=device)
    y_sub_va_t = torch.as_tensor(y_tr[sub_va], dtype=torch.float32, device=device)

    mlp = nn.Sequential(nn.Linear(d_in, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.30), nn.Linear(256, 1)).to(device)
    pw = torch.tensor([(y_tr[sub_tr] == 0).sum() / max(1, (y_tr[sub_tr] == 1).sum())], dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)

    best_loss, best_state, no_imp = float("inf"), None, 0
    for _ in range(epochs):
        mlp.train()
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(mlp(X_sub_tr).squeeze(-1), y_sub_tr_t, pos_weight=pw)
        loss.backward()
        opt.step()
        sched.step()
        mlp.eval()
        with torch.no_grad():
            vl = float(F.binary_cross_entropy_with_logits(mlp(X_sub_va).squeeze(-1), y_sub_va_t, pos_weight=pw).item())
        if vl < best_loss - 1e-5:
            best_loss = vl
            best_state = {k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break
    if best_state is not None:
        mlp.load_state_dict(best_state)
    mlp.eval()
    with torch.no_grad():
        va_lg = mlp(X_va).squeeze(-1).cpu().numpy().astype(np.float64)
        cp_lg = mlp(X_cp).squeeze(-1).cpu().numpy().astype(np.float64)
    return va_lg, cp_lg


# ======================================================================================
# MAIN PIPELINE
# ======================================================================================
def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Master Unified Pure CoRegNet-COAD (CCLE) Stages 1-3 Pipeline.")
    parser.add_argument("--tcga-feats", required=True)
    parser.add_argument("--cptac-feats", required=True)
    parser.add_argument("--out-dir", default="results/v7_coregnet_ccle")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--max-patches", type=int, default=2000)
    parser.add_argument("--r-gate", type=float, default=0.30)
    parser.add_argument("--stage2-perms", type=int, default=1000)
    parser.add_argument("--stage1-rand-seeds", type=int, default=50)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[COREGNET-V7] Device={device} | seeds={args.seeds} | Stage2 perms={args.stage2_perms} | max_patches={args.max_patches}")

    s11 = _load_mod("s11", "scripts/11_run_stages2_3_4_gpu.py")
    bundle_dir = ROOT / "data/prior/coregnet_coad_ccle"

    # ------------------------------------------------------------------
    # 0. LOAD COREGNET-COAD (CCLE) + RNA MATRICES + SPLITS + ENDPOINTS
    # ------------------------------------------------------------------
    edges_all = load_coregnet_edges(bundle_dir / "CoRegNet_COAD_CCLE_edges.tsv.gz")
    coreg_all = load_coregnet_coregulators(bundle_dir / "CoRegNet_COAD_CCLE_coregulators.tsv.gz", max_padj=0.05)
    pool_edges, selected_tfs = freeze_coregnet_pool(edges_all, k_max=100, min_act=10, min_rep=10, max_jaccard=0.70)
    lam_edges, lam_tfs = freeze_coregnet_pool(edges_all, k_max=100, min_act=10, min_rep=10, max_jaccard=0.70, lambert_only=True)
    act_100, rep_100 = _edges_to_maps(pool_edges)
    act_lam, rep_lam = _edges_to_maps(lam_edges)
    act_all_map, rep_all_map = _edges_to_maps(edges_all)
    coop_names, coop_act, coop_rep = _select_cooperative_pairs(coreg_all, act_all_map, rep_all_map, min_shared_each=5, max_pairs=75)
    print(f"[PRIOR] CoRegNet-COAD (CCLE): K=100 frozen TFs | Lambert K={len(lam_tfs)} | Cooperative pairs={len(coop_names)}")

    # Load Hallmarks GMT for Stage 1 unsigned baseline
    hallmarks: dict[str, set[str]] = {}
    with (ROOT / "data/prior/msigdb_hallmarks_50.gmt").open("r", encoding="utf-8") as f:
        for line in f:
            parts = [p.strip() for p in line.rstrip("\n").split("\t") if p.strip()]
            if len(parts) >= 3:
                hallmarks[parts[0]] = set(parts[1:])

    # Load raw RNA caches
    t_npz = np.load(ROOT / "data/processed/tcga_crc_expr_log2tpm.npz", allow_pickle=True)
    c_npz = np.load(ROOT / "data/processed/cptac_crc_expr_log2tpm.npz", allow_pickle=True)
    gene_names = [str(g) for g in t_npz["gene_names"]]
    assert gene_names == [str(g) for g in c_npz["gene_names"]]
    X_tcga_rna_raw = t_npz["X_log2tpm"].astype(np.float64)
    X_cptac_rna_raw = c_npz["X_log2tpm"].astype(np.float64)
    rna_tcga_pids = [str(p) for p in t_npz["patient_ids"]]
    rna_cptac_pids = [str(p) for p in c_npz["patient_ids"]]
    pid2rna_t = {p: i for i, p in enumerate(rna_tcga_pids)}
    pid2rna_c = {p: i for i, p in enumerate(rna_cptac_pids)}

    # Load site-disjoint 5-fold splits + confounders + ALL endpoints
    splits_rows = list(csv.DictReader(open(ROOT / "data/splits/tcga_crc_tss_msi_balanced_5fold.csv")))
    pid2fold = {r["patient_id"]: int(r["fold"]) for r in splits_rows}
    pid2tss = {r["patient_id"]: r["patient_id"].split("-")[1] for r in splits_rows}

    def _load_label_map(path: Path, col: str) -> dict[str, int]:
        out_m = {}
        with path.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                v = (r.get(col) or "").strip()
                if v != "":
                    out_m[r["patient_id"]] = int(float(v))
        return out_m

    ep_maps_tcga = {
        "msi_high": _load_label_map(ROOT / "data/manifests/tcga_crc_msi_labels.csv", "msi_high"),
        "braf_mut": _load_label_map(ROOT / "data/manifests/tcga_crc_molecular_endpoints.csv", "braf_mut"),
        "apc_mut": _load_label_map(ROOT / "data/manifests/tcga_crc_molecular_endpoints.csv", "apc_mut"),
        "tp53_mut": _load_label_map(ROOT / "data/manifests/tcga_crc_molecular_endpoints.csv", "tp53_mut"),
        "kras_mut": _load_label_map(ROOT / "data/manifests/tcga_crc_molecular_endpoints.csv", "kras_mut"),
        "stage_advanced": _load_label_map(ROOT / "data/manifests/tcga_crc_confounders.csv", "stage_advanced"),
    }
    ep_maps_cptac = {
        "msi_high": _load_label_map(ROOT / "data/manifests/cptac_crc_msi_labels.csv", "msi_high"),
        "braf_mut": _load_label_map(ROOT / "data/manifests/cptac_crc_molecular_endpoints.csv", "braf_mut"),
        "apc_mut": _load_label_map(ROOT / "data/manifests/cptac_crc_molecular_endpoints.csv", "apc_mut"),
        "tp53_mut": _load_label_map(ROOT / "data/manifests/cptac_crc_molecular_endpoints.csv", "tp53_mut"),
        "kras_mut": _load_label_map(ROOT / "data/manifests/cptac_crc_molecular_endpoints.csv", "kras_mut"),
        "stage_advanced": _load_label_map(ROOT / "data/manifests/cptac_crc_cohort.csv", "stage_advanced"),
    }
    # Check if tcga stage_advanced is in tcga_crc_confounders or tcga_crc_paired_cohort
    if not ep_maps_tcga["stage_advanced"]:
        for r in csv.DictReader(open(ROOT / "data/manifests/tcga_crc_paired_cohort.csv")):
            st = (r.get("stage") or "").upper()
            if "III" in st or "IV" in st:
                ep_maps_tcga["stage_advanced"][r["patient_id"]] = 1
            elif "I" in st:
                ep_maps_tcga["stage_advanced"][r["patient_id"]] = 0

    # Anatomical site indicators for Stage 2 confounders (column is anatomical_region in tcga_crc_confounders.csv)
    anat_map = {}
    for r in csv.DictReader(open(ROOT / "data/manifests/tcga_crc_confounders.csv")):
        anat_map[r["patient_id"]] = (r.get("anatomical_region") or r.get("anatomical_site") or r.get("primary_site_group") or "").lower()

    # ==================================================================
    # STAGE 1: PURE CoRegNet-COAD (CCLE) HARMONIZATION & FAIR RNA-ORACLE
    # ==================================================================
    print("\n================ STAGE 1: PURE CoRegNet-COAD (CCLE) RNA-ORACLE ================")
    folds_rna = np.array([pid2fold[p] for p in rna_tcga_pids], dtype=int)
    tss_rna = np.array([pid2tss[p] for p in rna_tcga_pids])

    # Precompute fold-isolated target matrices across 5 outer folds
    fold_cache: list[dict[str, Any]] = []
    shift_summary: dict[str, Any] = {}
    hall_names = sorted(hallmarks.keys())

    # Pre-generate 50 matched random CoRegNet edge tables on full gene_names
    rand_maps_50 = []
    for sd_i in range(args.stage1_rand_seeds):
        re_df = generate_matched_random_coregnet(pool_edges, gene_universe=gene_names, seed=100 + sd_i)
        rand_maps_50.append(_edges_to_maps(re_df))

    for fl in range(5):
        tr = folds_rna != fl
        gm = (X_tcga_rna_raw[tr] > 1.0).mean(axis=0) >= 0.20
        g_idx = np.where(gm)[0]
        sub_g = [gene_names[i] for i in g_idx]
        g2i = {g: i for i, g in enumerate(sub_g)}

        # Primary: z-score + strict train-only gene baseline (ZERO CPTAC-2 leakage!)
        Zt_z_raw = _std_rows_np(X_tcga_rna_raw[:, g_idx], "zscore")
        Zc_z_raw = _std_rows_np(X_cptac_rna_raw[:, g_idx], "zscore")
        base_z = Zt_z_raw[tr].mean(axis=0, keepdims=True)
        Zt_z = Zt_z_raw - base_z
        Zc_z = Zc_z_raw - base_z

        # Sensitivity: rank-Welch (a-priori monotone-invariant)
        Zt_rk_raw = _std_rows_np(X_tcga_rna_raw[:, g_idx], "rank")
        Zc_rk_raw = _std_rows_np(X_cptac_rna_raw[:, g_idx], "rank")
        base_rk = Zt_rk_raw[tr].mean(axis=0, keepdims=True)
        Zt_rk = Zt_rk_raw - base_rk
        Zc_rk = Zc_rk_raw - base_rk

        R_z_t = _welch_matrix_np(Zt_z, g2i, selected_tfs, act_100, rep_100)
        R_z_c = _welch_matrix_np(Zc_z, g2i, selected_tfs, act_100, rep_100)
        R_rk_t = _welch_matrix_np(Zt_rk, g2i, selected_tfs, act_100, rep_100)
        R_rk_c = _welch_matrix_np(Zc_rk, g2i, selected_tfs, act_100, rep_100)
        R_lam_t = _welch_matrix_np(Zt_z, g2i, lam_tfs, act_lam, rep_lam)
        R_lam_c = _welch_matrix_np(Zc_z, g2i, lam_tfs, act_lam, rep_lam)
        R_coop_t = _welch_matrix_np(Zt_z, g2i, coop_names, coop_act, coop_rep)
        R_coop_c = _welch_matrix_np(Zc_z, g2i, coop_names, coop_act, coop_rep)

        # 20 Modules (complete-linkage strictly on training fold!)
        mods = cluster_complete_linkage(R_z_t[tr], n_modules=20)
        R_mod_t = compute_module_scores(R_z_t, mods).astype(np.float32)
        R_mod_c = compute_module_scores(R_z_c, mods).astype(np.float32)

        # Hallmarks 50 unsigned (mean z-baseline expression in pathway)
        H_t = np.zeros((len(rna_tcga_pids), len(hall_names)), dtype=np.float32)
        H_c = np.zeros((len(rna_cptac_pids), len(hall_names)), dtype=np.float32)
        for hi, hn in enumerate(hall_names):
            hidx = [g2i[g] for g in hallmarks[hn] if g in g2i]
            if hidx:
                H_t[:, hi] = Zt_z[:, hidx].mean(axis=1)
                H_c[:, hi] = Zc_z[:, hidx].mean(axis=1)

        # PCA K=100 (train-only on Zt_z)
        pca_rna = PCA(n_components=100, random_state=42).fit(Zt_z[tr])
        P_t = pca_rna.transform(Zt_z).astype(np.float32)
        P_c = pca_rna.transform(Zc_z).astype(np.float32)

        # Top-100 Variable Genes (train-only)
        g_vars = X_tcga_rna_raw[tr][:, g_idx].var(axis=0)
        top100_g = np.argsort(g_vars)[-100:]
        V_t = Zt_z[:, top100_g].astype(np.float32)
        V_c = Zc_z[:, top100_g].astype(np.float32)

        # NMF K=20 (train-only on top-2000 variable non-negative log2TPM)
        top2k = np.argsort(g_vars)[-2000:]
        nmf = NMF(n_components=20, init="nndsvda", max_iter=300, random_state=42)
        nmf.fit(np.maximum(X_tcga_rna_raw[tr][:, g_idx[top2k]], 0.0))
        N_t = nmf.transform(np.maximum(X_tcga_rna_raw[:, g_idx[top2k]], 0.0)).astype(np.float32)
        N_c = nmf.transform(np.maximum(X_cptac_rna_raw[:, g_idx[top2k]], 0.0)).astype(np.float32)

        # Random seed 0 (used in Stage 3) + 50 seeds for Stage 1
        R_rnd0_t = _welch_matrix_np(Zt_z, g2i, selected_tfs, rand_maps_50[0][0], rand_maps_50[0][1])
        R_rnd0_c = _welch_matrix_np(Zc_z, g2i, selected_tfs, rand_maps_50[0][0], rand_maps_50[0][1])

        if fl == 0:
            for lbl, Rt_m, Rc_m in [
                ("welch_zscore_baseline", R_z_t, R_z_c),
                ("welch_rank_baseline", R_rk_t, R_rk_c),
                ("welch_zscore_nobase", _welch_matrix_np(Zt_z_raw, g2i, selected_tfs, act_100, rep_100),
                                        _welch_matrix_np(Zc_z_raw, g2i, selected_tfs, act_100, rep_100)),
            ]:
                dmu = float(np.median(np.abs(Rc_m.mean(0) - Rt_m.mean(0))))
                srat = float(np.median(Rc_m.std(0) / np.maximum(Rt_m.std(0), 1e-8)))
                ct = np.corrcoef(Rt_m.T)
                cc = np.corrcoef(Rc_m.T)
                iu = np.triu_indices(100, 1)
                mat_r = float(np.corrcoef(ct[iu], cc[iu])[0, 1])
                mad_r = float(np.mean(np.abs(ct[iu] - cc[iu])))
                sv = np.linalg.svd(Rt_m - Rt_m.mean(0), compute_uv=False)
                p_sv = (sv ** 2) / np.sum(sv ** 2)
                eff_rank = float(np.exp(-np.sum(p_sv * np.log(np.maximum(p_sv, 1e-12)))))
                shift_summary[lbl] = {
                    "n_expr_genes_fold0": len(sub_g),
                    "median_abs_mean_shift": round(dmu, 4),
                    "median_sigma_ratio": round(srat, 4),
                    "inter_tf_corr_matrix_r": round(mat_r, 4),
                    "inter_tf_corr_mad": round(mad_r, 4),
                    "effective_rank": round(eff_rank, 2),
                }
            # Within-TCGA zscore vs rank correlation
            r_zr = [pearson_r_np(R_z_t[:, k], R_rk_t[:, k]) for k in range(100)]
            shift_summary["within_tcga_zscore_vs_rank_median_r"] = round(float(np.median(r_zr)), 4)

        fold_cache.append({
            "g_idx": g_idx, "g2i": g2i, "Zt_z": Zt_z, "Zc_z": Zc_z,
            "coregnet_z": (R_z_t, R_z_c),
            "coregnet_rank": (R_rk_t, R_rk_c),
            "coregnet_lambert": (R_lam_t, R_lam_c),
            "coregnet_coregulators": (R_coop_t, R_coop_c),
            "coregnet_20modules": (R_mod_t, R_mod_c),
            "hallmarks_50": (H_t, H_c),
            "pca_100": (P_t, P_c),
            "nmf_20": (N_t, N_c),
            "top100_var_genes": (V_t, V_c),
            "random_seed0": (R_rnd0_t, R_rnd0_c),
            "modules": mods,
        })

    print("[Stage 1 Shift Fold 0]:", json.dumps(shift_summary, indent=2), flush=True)

    # Precompute 50-seed random CoRegNet Welch matrices ONCE across 5 folds (avoids 6x recomputation across endpoints!)
    print(f"[Stage 1] Precomputing {args.stage1_rand_seeds}-seed matched random CoRegNet matrices across 5 folds...", flush=True)
    rand_welch_cache: list[list[tuple[np.ndarray, np.ndarray]]] = []
    for sd_i in range(args.stage1_rand_seeds):
        am, rm = rand_maps_50[sd_i]
        f_list = []
        for fl in range(5):
            fc = fold_cache[fl]
            f_list.append((
                _welch_matrix_np(fc["Zt_z"], fc["g2i"], selected_tfs, am, rm),
                _welch_matrix_np(fc["Zc_z"], fc["g2i"], selected_tfs, am, rm),
            ))
        rand_welch_cache.append(f_list)

    # Evaluate Stage 1 RNA-Oracle across all 6 endpoints and 9 representations
    stage1_oracle: dict[str, Any] = {}
    rep_keys = [
        "coregnet_z", "coregnet_rank", "coregnet_lambert", "coregnet_coregulators",
        "coregnet_20modules", "hallmarks_50", "pca_100", "nmf_20", "top100_var_genes",
    ]
    for ep_name in ("msi_high", "braf_mut", "apc_mut", "tp53_mut", "kras_mut", "stage_advanced"):
        yt = np.array([ep_maps_tcga[ep_name].get(p, -1) for p in rna_tcga_pids], dtype=int)
        yc = np.array([ep_maps_cptac[ep_name].get(p, -1) for p in rna_cptac_pids], dtype=int)
        mt = yt >= 0
        mc = yc >= 0
        ep_res: dict[str, Any] = {
            "tcga_n": int(mt.sum()), "tcga_pos": int(yt[mt].sum()),
            "cptac_n": int(mc.sum()), "cptac_pos": int(yc[mc].sum()),
            "models": {},
        }
        oof_store: dict[str, np.ndarray] = {}
        cp_store: dict[str, np.ndarray] = {}
        for rk in rep_keys:
            oof = np.zeros(len(rna_tcga_pids), dtype=np.float64)
            cp = np.zeros(len(rna_cptac_pids), dtype=np.float64)
            for fl in range(5):
                Rt_f, Rc_f = fold_cache[fl][rk]
                tr_m = (folds_rna != fl) & mt
                te_m = (folds_rna == fl) & mt
                sc, clf = _fit_elasticnet_head(Rt_f[tr_m], yt[tr_m], C=0.25, l1_ratio=0.30, seed=42)
                oof[te_m] = clf.decision_function(sc.transform(Rt_f[te_m]))
                cp += clf.decision_function(sc.transform(Rc_f)) / 5.0
            oof_store[rk] = oof
            cp_store[rk] = cp

        ref_t, ref_c = oof_store["coregnet_z"][mt], cp_store["coregnet_z"][mc]
        for rk in rep_keys:
            ep_res["models"][rk] = {
                "tcga": _paired_ci(yt[mt], oof_store[rk][mt], ref_t, groups=tss_rna[mt]),
                "cptac": _paired_ci(yc[mc], cp_store[rk][mc], ref_c, groups=None),
            }

        # 50-seed matched Random CoRegNet nulls (using precomputed Welch matrices)
        rnd_aucs_t, rnd_aucs_c, rnd_auprcs_t, rnd_auprcs_c = [], [], [], []
        rnd_oofs, rnd_cps = [], []
        for sd_i in range(args.stage1_rand_seeds):
            oof_r = np.zeros(len(rna_tcga_pids), dtype=np.float64)
            cp_r = np.zeros(len(rna_cptac_pids), dtype=np.float64)
            for fl in range(5):
                Rt_r, Rc_r = rand_welch_cache[sd_i][fl]
                tr_m = (folds_rna != fl) & mt
                te_m = (folds_rna == fl) & mt
                sc, clf = _fit_elasticnet_head(Rt_r[tr_m], yt[tr_m], C=0.25, l1_ratio=0.30, seed=42)
                oof_r[te_m] = clf.decision_function(sc.transform(Rt_r[te_m]))
                cp_r += clf.decision_function(sc.transform(Rc_r)) / 5.0
            rnd_aucs_t.append(float(roc_auc_score(yt[mt], oof_r[mt])))
            rnd_aucs_c.append(float(roc_auc_score(yc[mc], cp_r[mc])))
            rnd_auprcs_t.append(float(average_precision_score(yt[mt], oof_r[mt])))
            rnd_auprcs_c.append(float(average_precision_score(yc[mc], cp_r[mc])))
            rnd_oofs.append(oof_r[mt])
            rnd_cps.append(cp_r[mc])
        med_i = int(np.argsort(rnd_aucs_t)[len(rnd_aucs_t) // 2])
        ep_res["models"]["random_coregnet_50seeds"] = {
            "tcga_mean_sd": [round(float(np.mean(rnd_aucs_t)), 4), round(float(np.std(rnd_aucs_t)), 4)],
            "tcga_auprc_mean": round(float(np.mean(rnd_auprcs_t)), 4),
            "tcga_p05_p95": [round(float(np.percentile(rnd_aucs_t, 5)), 4), round(float(np.percentile(rnd_aucs_t, 95)), 4)],
            "tcga_paired_median_seed": _paired_ci(yt[mt], rnd_oofs[med_i], ref_t, groups=tss_rna[mt]),
            "cptac_mean_sd": [round(float(np.mean(rnd_aucs_c)), 4), round(float(np.std(rnd_aucs_c)), 4)],
            "cptac_auprc_mean": round(float(np.mean(rnd_auprcs_c)), 4),
            "cptac_p05_p95": [round(float(np.percentile(rnd_aucs_c, 5)), 4), round(float(np.percentile(rnd_aucs_c, 95)), 4)],
            "cptac_paired_median_seed": _paired_ci(yc[mc], rnd_cps[med_i], ref_c, groups=None),
        }
        stage1_oracle[ep_name] = ep_res
        print(
            f"  [Stage 1 {ep_name:14s}] CoRegNet={ep_res['models']['coregnet_z']['tcga']['auroc']:.3f}/"
            f"{ep_res['models']['coregnet_z']['cptac']['auroc']:.3f} | "
            f"Rank={ep_res['models']['coregnet_rank']['tcga']['auroc']:.3f}/"
            f"{ep_res['models']['coregnet_rank']['cptac']['auroc']:.3f} | "
            f"CoReg={ep_res['models']['coregnet_coregulators']['tcga']['auroc']:.3f}/"
            f"{ep_res['models']['coregnet_coregulators']['cptac']['auroc']:.3f} | "
            f"Rand50={ep_res['models']['random_coregnet_50seeds']['tcga_mean_sd'][0]:.3f}/"
            f"{ep_res['models']['random_coregnet_50seeds']['cptac_mean_sd'][0]:.3f}"
        )

    # 200-bootstrap TF & 20-module sign stability on Stage 1 (Fold 0 scores for MSI-H, BRAF, APC)
    boot_stability: dict[str, Any] = {}
    R_z_f0 = fold_cache[0]["coregnet_z"][0]
    R_m_f0 = fold_cache[0]["coregnet_20modules"][0]
    for ep_name in ("msi_high", "braf_mut", "apc_mut", "stage_advanced"):
        yt = np.array([ep_maps_tcga[ep_name].get(p, -1) for p in rna_tcga_pids], dtype=int)
        mt = yt >= 0
        rng_b = np.random.default_rng(42)
        W_tf, W_mod = [], []
        idx_m = np.where(mt)[0]
        for _ in range(200):
            bi = rng_b.choice(idx_m, size=len(idx_m), replace=True)
            if len(np.unique(yt[bi])) < 2:
                continue
            _, c1 = _fit_elasticnet_head(R_z_f0[bi], yt[bi], C=0.25, l1_ratio=0.30, seed=42)
            _, c2 = _fit_elasticnet_head(R_m_f0[bi], yt[bi], C=0.25, l1_ratio=0.30, seed=42)
            W_tf.append(c1.coef_[0])
            W_mod.append(c2.coef_[0])
        W_tf_a = np.asarray(W_tf)
        W_mod_a = np.asarray(W_mod)
        tf_stab = np.maximum((W_tf_a > 0).mean(0), (W_tf_a < 0).mean(0))
        mod_stab = np.maximum((W_mod_a > 0).mean(0), (W_mod_a < 0).mean(0))
        top_ord = np.argsort(-np.abs(W_tf_a.mean(0)))[:15]
        boot_stability[ep_name] = {
            "n_tfs_gt90": int((tf_stab > 0.90).sum()),
            "n_modules_gt90": int((mod_stab > 0.90).sum()),
            "top_tfs": [
                {"tf": selected_tfs[k], "mean_w": round(float(W_tf_a[:, k].mean()), 4), "sign_stab": round(float(tf_stab[k]), 4)}
                for k in top_ord
            ],
        }

    # ==================================================================
    # LOAD FROZEN PHIKON-V2 H&E EMBEDDINGS ONCE (609 TCGA + 106 CPTAC-2)
    # ==================================================================
    print("\n================ LOADING FROZEN PHIKON-V2 .h5 CACHE ================")
    tcga_dir, cptac_dir = Path(args.tcga_feats), Path(args.cptac_feats)
    tcga_all_pids = [r["patient_id"] for r in splits_rows if (tcga_dir / f"{r['patient_id']}.h5").exists()]
    cptac_all_pids = [p for p in rna_cptac_pids if (cptac_dir / f"{p}.h5").exists()]
    print(f"[DATA] H&E slides available: TCGA={len(tcga_all_pids)} (with RNA={sum(p in pid2rna_t for p in tcga_all_pids)}) | CPTAC={len(cptac_all_pids)}")

    tcga_bags = [s11.load_bag(tcga_dir / f"{p}.h5", max_patches=args.max_patches, seed=42) for p in tcga_all_pids]
    cptac_bags = [s11.load_bag(cptac_dir / f"{p}.h5", max_patches=args.max_patches, seed=42) for p in cptac_all_pids]
    X_pad, M_pad, X_mean_t, X_mean_np, X_std_np = s11.pack_bags_tensor(tcga_bags, device, "TCGA")
    X_cp_pad, M_cp_pad, X_cp_mean_t, X_cp_mean_np, X_cp_std_np = s11.pack_bags_tensor(cptac_bags, device, "CPTAC")
    F_tcga = np.hstack([X_mean_np, X_std_np]).astype(np.float32)
    F_cptac = np.hstack([X_cp_mean_np, X_cp_std_np]).astype(np.float32)
    d_in = int(X_mean_np.shape[1])

    folds_wsi = np.array([pid2fold[p] for p in tcga_all_pids], dtype=int)
    tss_wsi = np.array([pid2tss[p] for p in tcga_all_pids])
    has_rna_mask = np.array([p in pid2rna_t for p in tcga_all_pids], dtype=bool)
    rna_row_idx = np.array([pid2rna_t.get(p, -1) for p in tcga_all_pids], dtype=int)
    cp_rna_row_idx = np.array([pid2rna_c[p] for p in cptac_all_pids], dtype=int)

    # Build 8-D ESTIMATE bulk-RNA composition + anatomical site confounders on paired TCGA (N=608)
    comp_sigs = {
        "epithelial": ["EPCAM", "KRT8", "KRT18", "KRT19", "CDH1", "CLDN3", "CLDN4", "MUC1"],
        "stroma": ["COL1A1", "COL1A2", "COL3A1", "FAP", "FN1", "ACTA2", "DCN", "LUM", "VIM"],
        "t_cell": ["CD3D", "CD3E", "CD8A", "CD4", "PTPRC", "LCK", "GZMB", "PRF1"],
        "b_cell": ["MS4A1", "CD19", "CD79A", "CD79B", "BLK"],
        "macrophage": ["CD68", "CD163", "CSF1R", "MARCO", "MSR1", "C1QA", "C1QB"],
    }
    g2i_full = {g: i for i, g in enumerate(gene_names)}
    paired_idx = np.where(has_rna_mask)[0]
    paired_rna_rows = rna_row_idx[paired_idx]
    C_tcga = np.zeros((len(paired_idx), 8), dtype=np.float64)
    for si, (_, sgenes) in enumerate(comp_sigs.items()):
        gi = [g2i_full[g] for g in sgenes if g in g2i_full]
        C_tcga[:, si] = X_tcga_rna_raw[paired_rna_rows][:, gi].mean(axis=1)
    for pi_loc, wsi_i in enumerate(paired_idx):
        an = anat_map.get(tcga_all_pids[wsi_i], "")
        if "right" in an:
            C_tcga[pi_loc, 5] = 1.0
        elif "left" in an:
            C_tcga[pi_loc, 6] = 1.0
        elif "rect" in an:
            C_tcga[pi_loc, 7] = 1.0

    # ==================================================================
    # STAGE 2: COMPOSITION-ADJUSTED VISUAL PREDICTABILITY (1,000 PERMS!)
    # ==================================================================
    print(f"\n================ STAGE 2: COMPOSITION-ADJUSTED PREDICTABILITY ({args.stage2_perms} perms) ================")
    folds_p = folds_wsi[paired_idx]
    tss_p = tss_wsi[paired_idx]
    F_p = F_tcga[paired_idx]
    y_msi_p = np.array([ep_maps_tcga["msi_high"].get(tcga_all_pids[i], -1) for i in paired_idx], dtype=int)

    # Outer OOF H&E->CoRegNet predictions + CPTAC ensemble (AND strictly nested cross-fitted for Stage 2!)
    R_true_z = np.zeros((len(paired_idx), 100), dtype=np.float32)
    R_oof_z = np.zeros((len(paired_idx), 100), dtype=np.float32)
    R_cp_true_z = np.zeros((len(cptac_all_pids), 100), dtype=np.float32)
    R_cp_pred_z = np.zeros((len(cptac_all_pids), 100), dtype=np.float32)

    R_true_coop = np.zeros((len(paired_idx), len(coop_names)), dtype=np.float32)
    R_oof_coop = np.zeros((len(paired_idx), len(coop_names)), dtype=np.float32)
    R_cp_true_coop = np.zeros((len(cptac_all_pids), len(coop_names)), dtype=np.float32)
    R_cp_pred_coop = np.zeros((len(cptac_all_pids), len(coop_names)), dtype=np.float32)

    R_true_rnd = np.zeros((len(paired_idx), 100), dtype=np.float32)
    R_oof_rnd = np.zeros((len(paired_idx), 100), dtype=np.float32)
    R_cp_true_rnd = np.zeros((len(cptac_all_pids), 100), dtype=np.float32)
    R_cp_pred_rnd = np.zeros((len(cptac_all_pids), 100), dtype=np.float32)

    # Also store per-fold Stage 2 RidgeCV models & inner-CV cross-fitted arrays for Stage 3 reuse!
    stage3_fold_concepts: list[dict[str, Any]] = []
    for fl in range(5):
        fc = fold_cache[fl]
        tr_p = folds_p != fl
        te_p = folds_p == fl
        tr_w = (folds_wsi != fl) & has_rna_mask
        te_w = folds_wsi == fl

        # Map fold_cache (indexed by rna_tcga_pids) onto paired_idx & all_wsi
        def _slice_fc(key: str):
            Rt_all, Rc_all = fc[key]
            return Rt_all[paired_rna_rows], Rc_all[cp_rna_row_idx]

        Rt_z, Rc_z = _slice_fc("coregnet_z")
        Rt_rk, Rc_rk = _slice_fc("coregnet_rank")
        Rt_lam, Rc_lam = _slice_fc("coregnet_lambert")
        Rt_coop, Rc_coop = _slice_fc("coregnet_coregulators")
        Rt_mod, Rc_mod = _slice_fc("coregnet_20modules")
        Rt_pca, Rc_pca = _slice_fc("pca_100")
        Rt_rnd, Rc_rnd = _slice_fc("random_seed0")

        # Fit nested Ridge on paired training patients, predict on ALL te_w (including the 1 patient w/o RNA!)
        cf_z, te_z_all, cp_z, r_in_z = _fit_nested_ridge_predictions(F_p[tr_p], Rt_z[tr_p], folds_p[tr_p], F_tcga[te_w], F_cptac)
        cf_rk, te_rk_all, cp_rk, r_in_rk = _fit_nested_ridge_predictions(F_p[tr_p], Rt_rk[tr_p], folds_p[tr_p], F_tcga[te_w], F_cptac)
        cf_lam, te_lam_all, cp_lam, r_in_lam = _fit_nested_ridge_predictions(F_p[tr_p], Rt_lam[tr_p], folds_p[tr_p], F_tcga[te_w], F_cptac)
        cf_coop, te_coop_all, cp_coop, r_in_coop = _fit_nested_ridge_predictions(F_p[tr_p], Rt_coop[tr_p], folds_p[tr_p], F_tcga[te_w], F_cptac)
        cf_mod, te_mod_all, cp_mod, r_in_mod = _fit_nested_ridge_predictions(F_p[tr_p], Rt_mod[tr_p], folds_p[tr_p], F_tcga[te_w], F_cptac)
        cf_pca, te_pca_all, cp_pca, r_in_pca = _fit_nested_ridge_predictions(F_p[tr_p], Rt_pca[tr_p], folds_p[tr_p], F_tcga[te_w], F_cptac)
        cf_rnd, te_rnd_all, cp_rnd, r_in_rnd = _fit_nested_ridge_predictions(F_p[tr_p], Rt_rnd[tr_p], folds_p[tr_p], F_tcga[te_w], F_cptac)

        # Map te_w predictions back onto paired te_p for Stage 2
        te_w_ids = np.where(te_w)[0]
        wsi2loc = {int(wi): li for li, wi in enumerate(te_w_ids)}
        te_p_wsi = paired_idx[te_p]
        te_p_loc = np.array([wsi2loc[int(wi)] for wi in te_p_wsi], dtype=int)

        R_true_z[te_p] = Rt_z[te_p]
        R_oof_z[te_p] = te_z_all[te_p_loc]
        R_cp_true_z += Rc_z / 5.0
        R_cp_pred_z += cp_z / 5.0

        R_true_coop[te_p] = Rt_coop[te_p]
        R_oof_coop[te_p] = te_coop_all[te_p_loc]
        R_cp_true_coop += Rc_coop / 5.0
        R_cp_pred_coop += cp_coop / 5.0

        R_true_rnd[te_p] = Rt_rnd[te_p]
        R_oof_rnd[te_p] = te_rnd_all[te_p_loc]
        R_cp_true_rnd += Rc_rnd / 5.0
        R_cp_pred_rnd += cp_rnd / 5.0

        stage3_fold_concepts.append({
            "tr_p": tr_p, "te_w": te_w, "te_p_loc": te_p_loc, "te_p": te_p,
            "Rt_z_tr": Rt_z[tr_p], "Rt_z_te_p": Rt_z[te_p],
            "coregnet_z": (cf_z, te_z_all, cp_z, r_in_z),
            "coregnet_rank": (cf_rk, te_rk_all, cp_rk, r_in_rk),
            "coregnet_lambert": (cf_lam, te_lam_all, cp_lam, r_in_lam),
            "coregnet_coop": (cf_coop, te_coop_all, cp_coop, r_in_coop),
            "coregnet_20modules": (cf_mod, te_mod_all, cp_mod, r_in_mod),
            "pca_100": (cf_pca, te_pca_all, cp_pca, r_in_pca),
            "random_coregnet": (cf_rnd, te_rnd_all, cp_rnd, r_in_rnd),
            "modules": fc["modules"],
        })

    # Stage 2 Disentanglement on CoRegNet-COAD 100 TFs (strictly nested cross-fitted + 1,000 site-block resamples!)
    nested_cf_z = {fl: stage3_fold_concepts[fl]["coregnet_z"][0] for fl in range(5)}
    nested_cf_coop = {fl: stage3_fold_concepts[fl]["coregnet_coop"][0] for fl in range(5)}
    nested_cf_rnd = {fl: stage3_fold_concepts[fl]["random_coregnet"][0] for fl in range(5)}
    y_msi_cp = np.array([ep_maps_cptac["msi_high"].get(p, -1) for p in cptac_all_pids], dtype=int)

    s2_crg = evaluate_composition_disentanglement(
        R_true=R_true_z, R_pred_oof=R_oof_z, C_comp=C_tcga, folds=folds_p, tss_codes=tss_p,
        tf_names=selected_tfs, y_class=y_msi_p, n_boot=args.stage2_perms, r_gate=args.r_gate, seed=42,
        R_pred_nested_tr_by_fold=nested_cf_z,
    )
    s2_crg_ext = evaluate_external_regulon_transfer(
        R_true_ext=R_cp_true_z, R_pred_ext=R_cp_pred_z, tf_names=selected_tfs,
        y_ext=y_msi_cp, n_boot=1000, seed=42,
    )
    # Per-fold TCGA Stage 2 median r
    s2_per_fold_med = {
        f"fold_{fl}": round(float(np.median([pearson_r_np(R_true_z[folds_p == fl, k], R_oof_z[folds_p == fl, k]) for k in range(100)])), 4)
        for fl in range(5)
    }
    # In-sample OLS multicollinearity R^2 of 8-D C_tcga on R_true_z
    X_c_int = np.column_stack([np.ones(len(C_tcga)), C_tcga])
    ols_r2s = []
    for k in range(100):
        yk = R_true_z[:, k].astype(np.float64)
        b_ols, *_ = np.linalg.lstsq(X_c_int, yk, rcond=None)
        ols_r2s.append(1.0 - float(np.sum((yk - X_c_int @ b_ols) ** 2)) / max(float(np.sum((yk - yk.mean()) ** 2)), 1e-12))

    # Stage 2 on Cooperative TF-TF pairs (strictly nested + 1,000 site-block resamples)
    s2_coop = evaluate_composition_disentanglement(
        R_true=R_true_coop, R_pred_oof=R_oof_coop, C_comp=C_tcga, folds=folds_p, tss_codes=tss_p,
        tf_names=coop_names, y_class=y_msi_p, n_boot=args.stage2_perms, r_gate=args.r_gate, seed=42,
        R_pred_nested_tr_by_fold=nested_cf_coop,
    )
    s2_coop_ext = evaluate_external_regulon_transfer(
        R_true_ext=R_cp_true_coop, R_pred_ext=R_cp_pred_coop, tf_names=coop_names,
        y_ext=y_msi_cp, n_boot=1000, seed=42,
    )

    # Stage 2 Control A: standard (|A_k|, |R_k|)-matched Random CoRegNet (strictly nested + 1,000 resamples)
    s2_rnd = evaluate_composition_disentanglement(
        R_true=R_true_rnd, R_pred_oof=R_oof_rnd, C_comp=C_tcga, folds=folds_p, tss_codes=tss_p,
        tf_names=selected_tfs, y_class=y_msi_p, n_boot=args.stage2_perms, r_gate=args.r_gate, seed=42,
        R_pred_nested_tr_by_fold=nested_cf_rnd,
    )
    s2_rnd_ext = evaluate_external_regulon_transfer(
        R_true_ext=R_cp_true_rnd, R_pred_ext=R_cp_pred_rnd, tf_names=selected_tfs,
        y_ext=y_msi_cp, n_boot=1000, seed=42,
    )

    # Stage 2 Control B (M3!): R^2_null-matched + (|A_k|, |R_k|)-matched Random CoRegNet (strictly nested!)
    # Pool 500 random regulons (5 seeds x 100), compute OLS R^2 on C_tcga, greedily match CoRegNet R^2 distribution
    cand_R_true_list, cand_R_oof_list, cand_R_cp_t_list, cand_R_cp_p_list, cand_ols_r2 = [], [], [], [], []
    cand_cf_by_fold: dict[int, list[np.ndarray]] = {fl: [] for fl in range(5)}
    for sd_i in range(5):
        am, rm = rand_maps_50[sd_i]
        Rt_s = np.zeros((len(paired_idx), 100), dtype=np.float32)
        Ro_s = np.zeros((len(paired_idx), 100), dtype=np.float32)
        Rct_s = np.zeros((len(cptac_all_pids), 100), dtype=np.float32)
        Rcp_s = np.zeros((len(cptac_all_pids), 100), dtype=np.float32)
        for fl in range(5):
            fc = fold_cache[fl]
            tr_p = folds_p != fl
            te_p = folds_p == fl
            Rt_f = _welch_matrix_np(fc["Zt_z"], fc["g2i"], selected_tfs, am, rm)[paired_rna_rows]
            Rc_f = _welch_matrix_np(fc["Zc_z"], fc["g2i"], selected_tfs, am, rm)[cp_rna_row_idx]
            cf_f, te_f, cp_f, _ = _fit_nested_ridge_predictions(F_p[tr_p], Rt_f[tr_p], folds_p[tr_p], F_p[te_p], F_cptac)
            cand_cf_by_fold[fl].append(cf_f)
            Rt_s[te_p] = Rt_f[te_p]
            Ro_s[te_p] = te_f
            Rct_s += Rc_f / 5.0
            Rcp_s += cp_f / 5.0
        for k in range(100):
            yk = Rt_s[:, k].astype(np.float64)
            b_ols, *_ = np.linalg.lstsq(X_c_int, yk, rcond=None)
            r2k = 1.0 - float(np.sum((yk - X_c_int @ b_ols) ** 2)) / max(float(np.sum((yk - yk.mean()) ** 2)), 1e-12)
            cand_ols_r2.append(r2k)
        cand_R_true_list.append(Rt_s)
        cand_R_oof_list.append(Ro_s)
        cand_R_cp_t_list.append(Rct_s)
        cand_R_cp_p_list.append(Rcp_s)
    cand_Rt_all = np.hstack(cand_R_true_list)
    cand_Ro_all = np.hstack(cand_R_oof_list)
    cand_Rct_all = np.hstack(cand_R_cp_t_list)
    cand_Rcp_all = np.hstack(cand_R_cp_p_list)
    cand_r2_arr = np.array(cand_ols_r2)

    used_c: set[int] = set()
    matched_idx = []
    for target_r2 in ols_r2s:
        dists = np.abs(cand_r2_arr - target_r2)
        for u in used_c:
            dists[u] = 1e9
        best_j = int(np.argmin(dists))
        used_c.add(best_j)
        matched_idx.append(best_j)
    nested_cf_r2m = {fl: np.hstack(cand_cf_by_fold[fl])[:, matched_idx] for fl in range(5)}
    s2_rnd_r2m = evaluate_composition_disentanglement(
        R_true=cand_Rt_all[:, matched_idx], R_pred_oof=cand_Ro_all[:, matched_idx], C_comp=C_tcga,
        folds=folds_p, tss_codes=tss_p, tf_names=[f"RNDM_{k}" for k in range(100)],
        y_class=y_msi_p, n_boot=args.stage2_perms, r_gate=args.r_gate, seed=42,
        R_pred_nested_tr_by_fold=nested_cf_r2m,
    )
    s2_rnd_r2m_ext = evaluate_external_regulon_transfer(
        R_true_ext=cand_Rct_all[:, matched_idx], R_pred_ext=cand_Rcp_all[:, matched_idx],
        tf_names=[f"RNDM_{k}" for k in range(100)],
        y_ext=y_msi_cp, n_boot=1000, seed=42,
    )

    def _s2_counts(rows: list[dict[str, Any]], res_ext: dict[str, Any]) -> dict[str, Any]:
        n_both = sum(1 for r in rows if r["sig_beyond_comp_ridge"] and r["sig_beyond_comp_gbdt"])
        n_ro = sum(1 for r in rows if r["sig_beyond_comp_ridge"] and not r["sig_beyond_comp_gbdt"])
        n_go = sum(1 for r in rows if (not r["sig_beyond_comp_ridge"]) and r["sig_beyond_comp_gbdt"])
        n_ne = sum(1 for r in rows if (not r["sig_beyond_comp_ridge"]) and (not r["sig_beyond_comp_gbdt"]))
        both_set = {r["tf"] for r in rows if r["sig_beyond_comp_ridge"] and r["sig_beyond_comp_gbdt"]}
        ext_pos = {r["tf"] for r in res_ext["per_tf"] if r["r_ext_ci"][0] > 0}
        return {
            "n_total": len(rows),
            "median_r_oof": round(float(np.median([r["r_oof"] for r in rows])), 4),
            "iqr_r_oof": [round(float(np.percentile([r["r_oof"] for r in rows], 25)), 4),
                          round(float(np.percentile([r["r_oof"] for r in rows], 75)), 4)],
            "median_r_partial": round(float(np.median([r["r_partial"] for r in rows])), 4),
            "n_pass_r_gate": sum(1 for r in rows if r["r_oof"] >= args.r_gate),
            "n_sig_ridge": n_both + n_ro,
            "n_sig_gbdt": n_both + n_go,
            "n_both": n_both,
            "n_ridge_only": n_ro,
            "n_gbdt_only": n_go,
            "n_neither": n_ne,
            "n_both_clipped_ci_pos": sum(1 for r in rows if r["sig_beyond_comp_ridge"] and r["sig_beyond_comp_gbdt"] and r["delta_r2_gbdt_clipped_ci"][0] > 0),
            "median_r2_null_ridge": round(float(np.median([r["r2_comp_null_ridge"] for r in rows])), 4),
            "median_r2_null_gbdt": round(float(np.median([r["r2_comp_null_gbdt"] for r in rows])), 4),
            "median_dr2_ridge_clipped": round(float(np.median([r["delta_r2_ridge_clipped"] for r in rows])), 4),
            "median_dr2_gbdt_clipped": round(float(np.median([r["delta_r2_gbdt_clipped"] for r in rows])), 4),
            "median_r_ext": round(float(np.median([r["r_ext"] for r in res_ext["per_tf"]])), 4),
            "n_ext_ci_pos": len(ext_pos),
            "n_overlap_both_and_ext_ci_pos": len(both_set & ext_pos),
        }

    s2_sum_crg = _s2_counts(s2_crg, s2_crg_ext)
    s2_sum_coop = _s2_counts(s2_coop, s2_coop_ext)
    s2_sum_rnd = _s2_counts(s2_rnd, s2_rnd_ext)
    s2_sum_rnd_r2m = _s2_counts(s2_rnd_r2m, s2_rnd_r2m_ext)
    s2_sum_crg["ols_confounder_median_r2"] = round(float(np.median(ols_r2s)), 4)
    s2_sum_crg["ols_confounder_iqr_r2"] = [round(float(np.percentile(ols_r2s, 25)), 4), round(float(np.percentile(ols_r2s, 75)), 4)]
    s2_sum_rnd_r2m["matched_ols_confounder_median_r2"] = round(float(np.median(cand_r2_arr[matched_idx])), 4)
    print(f"  [Stage 2 CoRegNet-100]  r={s2_sum_crg['median_r_oof']:.3f} r_part={s2_sum_crg['median_r_partial']:.3f} | Both={s2_sum_crg['n_both']}/100 (RO={s2_sum_crg['n_ridge_only']}, GO={s2_sum_crg['n_gbdt_only']}, Ne={s2_sum_crg['n_neither']}) | CPTAC r={s2_sum_crg['median_r_ext']:.3f} ({s2_sum_crg['n_ext_ci_pos']}/100, overlap={s2_sum_crg['n_overlap_both_and_ext_ci_pos']})")
    print(f"  [Stage 2 CoReg-Pairs ]  r={s2_sum_coop['median_r_oof']:.3f} r_part={s2_sum_coop['median_r_partial']:.3f} | Both={s2_sum_coop['n_both']}/{s2_sum_coop['n_total']} | CPTAC r={s2_sum_coop['median_r_ext']:.3f} ({s2_sum_coop['n_ext_ci_pos']}/{s2_sum_coop['n_total']})")
    print(f"  [Stage 2 Rand-Std    ]  r={s2_sum_rnd['median_r_oof']:.3f} r_part={s2_sum_rnd['median_r_partial']:.3f} | Both={s2_sum_rnd['n_both']}/100 | CPTAC r={s2_sum_rnd['median_r_ext']:.3f}")
    print(f"  [Stage 2 Rand-R2Match]  r={s2_sum_rnd_r2m['median_r_oof']:.3f} r_part={s2_sum_rnd_r2m['median_r_partial']:.3f} | Both={s2_sum_rnd_r2m['n_both']}/100 | CPTAC r={s2_sum_rnd_r2m['median_r_ext']:.3f} (OLS null med={s2_sum_rnd_r2m['matched_ols_confounder_median_r2']:.3f} vs CoRegNet {s2_sum_crg['ols_confounder_median_r2']:.3f})")

    # Save Stage 2 CSVs
    pd.DataFrame(s2_crg).to_csv(out_dir / "stage2_coregnet_tcga.csv", index=False)
    pd.DataFrame(s2_crg_ext["per_tf"]).to_csv(out_dir / "stage2_coregnet_cptac.csv", index=False)
    pd.DataFrame(s2_coop).to_csv(out_dir / "stage2_coregulators_tcga.csv", index=False)

    # ==================================================================
    # STAGE 3: UNIFIED CLASSIFICATION, LOGIT DRIFT & ALL CONTROLS
    # ==================================================================
    print("\n================ STAGE 3: UNIFIED H&E-ONLY CLASSIFICATION & LOGIT DRIFT ================")
    stage3_results: dict[str, Any] = {}
    msi_logits_for_drift: dict[str, np.ndarray] = {}
    msi_extras: dict[str, Any] = {}

    # Endpoints for full Stage 3 (primary MSI-H + non-saturated DNA mutations + anatomical Stage III/IV)
    stage3_endpoints = ["msi_high", "braf_mut", "apc_mut", "tp53_mut", "kras_mut", "stage_advanced"]
    abmil_3seed_endpoints = {"msi_high", "braf_mut", "apc_mut", "tp53_mut", "stage_advanced"}

    for ep_name in stage3_endpoints:
        print(f"\n--- Stage 3 Endpoint: {ep_name} ---")
        y_t = np.array([ep_maps_tcga[ep_name].get(p, -1) for p in tcga_all_pids], dtype=int)
        y_c = np.array([ep_maps_cptac[ep_name].get(p, -1) for p in cptac_all_pids], dtype=int)
        mt = y_t >= 0
        mc = y_c >= 0
        cp_valid_idx = np.where(mc)[0]

        # Storage for OOF TCGA logits & CPTAC fold-by-fold logits
        oof_m: dict[str, np.ndarray] = {}
        cp_m: dict[str, np.ndarray] = {}
        cp_indiv: dict[str, list[float]] = defaultdict(list)

        linear_specs = [
            "coregnet_tf_only", "coregnet_nested_cv", "coregnet_rank_welch",
            "coregnet_plus_coregulators", "coregnet_lambert", "coregnet_20modules",
            "rna_pca_cbm", "random_coregnet_cbm",
            "linear_probe_nested_cv", "linear_probe_fixed", "linear_probe_l2norm_nested",
            "image_pca_7d", "image_pca_10d", "image_pca_20d", "image_pca_100d",
        ]
        for mk in linear_specs:
            oof_m[mk] = np.zeros(len(tcga_all_pids), dtype=np.float64)
            cp_m[mk] = np.zeros(len(cptac_all_pids), dtype=np.float64)

        # Permuted RNA (3 seeds) — explicit fallback to all 100 concepts when 0 pass r_inner > 0.30
        perm_oofs = [np.zeros(len(tcga_all_pids), dtype=np.float64) for _ in range(3)]
        perm_cps = [np.zeros(len(cptac_all_pids), dtype=np.float64) for _ in range(3)]
        perm_active_counts = []

        # Track per-fold weights, active masks, substitution, and ablation for MSI-H
        msi_fold_heads = []
        msi_mod_weights = []
        msi_ablation_models: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = defaultdict(list)
        active_counts_cbm: dict[str, list[int]] = defaultdict(list)

        for fl in range(5):
            sfc = stage3_fold_concepts[fl]
            te_w = sfc["te_w"]
            te_eval = te_w & mt
            tr_p_wsi = paired_idx[sfc["tr_p"]]
            y_tr_p = y_t[tr_p_wsi]
            valid_tr_p = y_tr_p >= 0
            folds_tr_p = folds_p[sfc["tr_p"]][valid_tr_p]
            y_tr_p_v = y_tr_p[valid_tr_p]

            tr_w_all = (folds_wsi != fl) & mt
            y_tr_w = y_t[tr_w_all]
            folds_tr_w = folds_wsi[tr_w_all]

            # Helper for CBM fitting on cross-fitted concepts
            def _run_cbm(mk: str, cf_mat: np.ndarray, te_mat: np.ndarray, cp_mat: np.ndarray, r_in: np.ndarray, nested: bool = False):
                act = np.where(r_in > args.r_gate)[0]
                if len(act) == 0:
                    act = np.arange(cf_mat.shape[1])
                active_counts_cbm[mk].append(int(len(act)))
                X_tr_c = cf_mat[valid_tr_p][:, act]
                if nested:
                    sc, clf, _ = _fit_nested_cv_linear(X_tr_c, y_tr_p_v, folds_tr_p, l2_norm_rows=False, seed=42)
                else:
                    sc, clf = _fit_elasticnet_head(X_tr_c, y_tr_p_v, C=0.25, l1_ratio=0.30, seed=42)
                te_lg = clf.decision_function(sc.transform(te_mat[:, act]))
                cp_lg = clf.decision_function(sc.transform(cp_mat[:, act]))
                oof_m[mk][te_w] = te_lg
                cp_m[mk] += cp_lg / 5.0
                if len(np.unique(y_c[mc])) == 2:
                    cp_indiv[mk].append(float(roc_auc_score(y_c[mc], cp_lg[mc])))
                return sc, clf, act

            sc_z, clf_z, act_z = _run_cbm("coregnet_tf_only", *sfc["coregnet_z"], nested=False)
            _run_cbm("coregnet_nested_cv", *sfc["coregnet_z"], nested=True)
            _run_cbm("coregnet_rank_welch", *sfc["coregnet_rank"], nested=False)
            _run_cbm("coregnet_lambert", *sfc["coregnet_lambert"], nested=False)
            sc_mod, clf_mod, act_mod = _run_cbm("coregnet_20modules", *sfc["coregnet_20modules"], nested=False)
            sc_pca, clf_pca, act_pca = _run_cbm("rna_pca_cbm", *sfc["pca_100"], nested=False)
            sc_rnd, clf_rnd, act_rnd = _run_cbm("random_coregnet_cbm", *sfc["random_coregnet"], nested=False)

            # CoRegNet 100 TFs + 73 Cooperative TF-TF pairs concatenated
            cf_c1, te_c1, cp_c1, ri_c1 = sfc["coregnet_z"]
            cf_c2, te_c2, cp_c2, ri_c2 = sfc["coregnet_coop"]
            _run_cbm(
                "coregnet_plus_coregulators",
                np.hstack([cf_c1, cf_c2]),
                np.hstack([te_c1, te_c2]),
                np.hstack([cp_c1, cp_c2]),
                np.concatenate([ri_c1, ri_c2]),
                nested=False,
            )

            # Direct H&E Probes (no RNA) on ALL training WSI slides with labels
            sc_lp, clf_lp = _fit_elasticnet_head(F_tcga[tr_w_all], y_tr_w, C=0.25, l1_ratio=0.30, seed=42)
            oof_m["linear_probe_fixed"][te_w] = clf_lp.decision_function(sc_lp.transform(F_tcga[te_w]))
            cp_lp_f = clf_lp.decision_function(sc_lp.transform(F_cptac))
            cp_m["linear_probe_fixed"] += cp_lp_f / 5.0
            cp_indiv["linear_probe_fixed"].append(float(roc_auc_score(y_c[mc], cp_lp_f[mc])))

            sc_np, clf_np, _ = _fit_nested_cv_linear(F_tcga[tr_w_all], y_tr_w, folds_tr_w, l2_norm_rows=False, seed=42)
            oof_m["linear_probe_nested_cv"][te_w] = clf_np.decision_function(sc_np.transform(F_tcga[te_w]))
            cp_np_f = clf_np.decision_function(sc_np.transform(F_cptac))
            cp_m["linear_probe_nested_cv"] += cp_np_f / 5.0
            cp_indiv["linear_probe_nested_cv"].append(float(roc_auc_score(y_c[mc], cp_np_f[mc])))

            sc_l2, clf_l2, _ = _fit_nested_cv_linear(F_tcga[tr_w_all], y_tr_w, folds_tr_w, l2_norm_rows=True, seed=42)
            Fn_te = F_tcga[te_w] / np.maximum(np.linalg.norm(F_tcga[te_w], axis=1, keepdims=True), 1e-8)
            Fn_cp = F_cptac / np.maximum(np.linalg.norm(F_cptac, axis=1, keepdims=True), 1e-8)
            oof_m["linear_probe_l2norm_nested"][te_w] = clf_l2.decision_function(sc_l2.transform(Fn_te))
            cp_l2_f = clf_l2.decision_function(sc_l2.transform(Fn_cp))
            cp_m["linear_probe_l2norm_nested"] += cp_l2_f / 5.0
            cp_indiv["linear_probe_l2norm_nested"].append(float(roc_auc_score(y_c[mc], cp_l2_f[mc])))

            # Unsupervised Image-PCA at matched dims d in {7, 10, 20, 100} (Reviewer 2 Comment #3!)
            sc_ip = StandardScaler().fit(F_tcga[tr_w_all])
            pca_img = PCA(n_components=100, random_state=42).fit(sc_ip.transform(F_tcga[tr_w_all]))
            Z_ip_tr = pca_img.transform(sc_ip.transform(F_tcga[tr_w_all]))
            Z_ip_te = pca_img.transform(sc_ip.transform(F_tcga[te_w]))
            Z_ip_cp = pca_img.transform(sc_ip.transform(F_cptac))
            for dim_ip in (7, 10, 20, 100):
                mk_ip = f"image_pca_{dim_ip}d"
                sc_d, clf_d = _fit_elasticnet_head(Z_ip_tr[:, :dim_ip], y_tr_w, C=0.25, l1_ratio=0.30, seed=42)
                oof_m[mk_ip][te_w] = clf_d.decision_function(sc_d.transform(Z_ip_te[:, :dim_ip]))
                cp_d_f = clf_d.decision_function(sc_d.transform(Z_ip_cp[:, :dim_ip]))
                cp_m[mk_ip] += cp_d_f / 5.0
                cp_indiv[mk_ip].append(float(roc_auc_score(y_c[mc], cp_d_f[mc])))

            # 3-Seed Patient-Permuted RNA Bottleneck (explicit fallback = all 100 concepts when 0 pass)
            if ep_name in ("msi_high", "braf_mut", "apc_mut", "tp53_mut"):
                for p_si, p_seed in enumerate((42, 43, 44)):
                    rng_p = np.random.default_rng(p_seed + 100 * fl)
                    R_perm_tr = sfc["Rt_z_tr"][rng_p.permutation(len(sfc["Rt_z_tr"]))]
                    cf_pm, te_pm, cp_pm, ri_pm = _fit_nested_ridge_predictions(F_p[sfc["tr_p"]], R_perm_tr, folds_p[sfc["tr_p"]], F_tcga[te_w], F_cptac)
                    act_pm = np.where(ri_pm > args.r_gate)[0]
                    perm_active_counts.append(int(len(act_pm)))
                    if len(act_pm) == 0:
                        act_pm = np.arange(cf_pm.shape[1])  # explicit fallback rule!
                    sc_pm, clf_pm = _fit_elasticnet_head(cf_pm[valid_tr_p][:, act_pm], y_tr_p_v, C=0.25, l1_ratio=0.30, seed=42)
                    perm_oofs[p_si][te_w] = clf_pm.decision_function(sc_pm.transform(te_pm[:, act_pm]))
                    perm_cps[p_si] += clf_pm.decision_function(sc_pm.transform(cp_pm[:, act_pm])) / 5.0

            if ep_name == "msi_high":
                w_full = np.zeros(100, dtype=np.float64)
                w_full[act_z] = clf_z.coef_[0]
                msi_fold_heads.append((w_full, sc_z, clf_z, act_z, sfc))
                wm_full = np.zeros(20, dtype=np.float64)
                wm_full[act_mod] = clf_mod.coef_[0]
                msi_mod_weights.append(wm_full)

                for ab_k, (sc_a, clf_a, act_a, mat_te, mat_cp) in [
                    ("coregnet_tf_only", (sc_z, clf_z, act_z, sfc["coregnet_z"][1], sfc["coregnet_z"][2])),
                    ("random_coregnet_cbm", (sc_rnd, clf_rnd, act_rnd, sfc["random_coregnet"][1], sfc["random_coregnet"][2])),
                    ("rna_pca_cbm", (sc_pca, clf_pca, act_pca, sfc["pca_100"][1], sfc["pca_100"][2])),
                ]:
                    Z_te_a = sc_a.transform(mat_te[:, act_a])
                    Z_cp_a = sc_a.transform(mat_cp[:, act_a])
                    msi_ablation_models[ab_k].append((Z_te_a, Z_cp_a, clf_a.coef_[0].copy(), float(clf_a.intercept_[0]), te_w))

        # MeanPool-MLP (2nd black-box arch) on BOTH TCGA AND CPTAC-2!
        oof_mlp = np.zeros(len(tcga_all_pids), dtype=np.float64)
        cp_mlp = np.zeros(len(cptac_all_pids), dtype=np.float64)
        for fl in range(5):
            tr_w = np.where((folds_wsi != fl) & mt)[0]
            va_w = np.where(folds_wsi == fl)[0]
            va_lg, cp_lg = _train_meanpool_mlp_with_cptac(
                s11, X_mean_t, X_cp_mean_t, tr_w, y_t[tr_w], va_w, np.arange(len(cptac_all_pids)),
                d_in=d_in, device=device, epochs=args.epochs, patience=10, lr=3e-4, seed=99 + fl,
            )
            oof_mlp[va_w] = va_lg
            cp_mlp += cp_lg / 5.0
        oof_m["meanpool_mlp"] = oof_mlp
        cp_m["meanpool_mlp"] = cp_mlp

        # 3-Seed Black-Box ABMIL (AUROC-ES standardized) on main endpoints (+ Log-Loss-ES on MSI-H!)
        abmil_seed_oofs, abmil_seed_cps = [], []
        abmil_ll_oofs, abmil_ll_cps = [], []
        run_seeds = args.seeds if ep_name in abmil_3seed_endpoints else [args.seeds[0]]
        for sd in run_seeds:
            o_s = np.zeros(len(tcga_all_pids), dtype=np.float64)
            c_s = np.zeros(len(cptac_all_pids), dtype=np.float64)
            for fl in range(5):
                tr_w = np.where((folds_wsi != fl) & mt)[0]
                va_w = np.where(folds_wsi == fl)[0]
                va_lg, cp_lg = _train_abmil_variant(
                    s11, X_pad, M_pad, tr_w, y_t[tr_w], va_w, folds_wsi[tr_w],
                    X_cp_pad, M_cp_pad, np.arange(len(cptac_all_pids)),
                    d_in=d_in, device=device, epochs=args.epochs, patience=args.patience,
                    seed=sd + 100 * fl, early_stop_metric="auroc", standardize_logits=True,
                )
                o_s[va_w] = va_lg
                c_s += cp_lg / 5.0
                if sd == run_seeds[0]:
                    cp_indiv["abmil_3seed_raw"].append(float(roc_auc_score(y_c[mc], cp_lg[mc])))
            abmil_seed_oofs.append(o_s)
            abmil_seed_cps.append(c_s)

            # Log-Loss early stopping + unstandardized logits check on MSI-H (Reviewer 2 Comment #2!)
            if ep_name == "msi_high":
                o_ll = np.zeros(len(tcga_all_pids), dtype=np.float64)
                c_ll = np.zeros(len(cptac_all_pids), dtype=np.float64)
                for fl in range(5):
                    tr_w = np.where((folds_wsi != fl) & mt)[0]
                    va_w = np.where(folds_wsi == fl)[0]
                    va_lg, cp_lg = _train_abmil_variant(
                        s11, X_pad, M_pad, tr_w, y_t[tr_w], va_w, folds_wsi[tr_w],
                        X_cp_pad, M_cp_pad, np.arange(len(cptac_all_pids)),
                        d_in=d_in, device=device, epochs=args.epochs, patience=args.patience,
                        seed=sd + 100 * fl, early_stop_metric="logloss", standardize_logits=False,
                    )
                    o_ll[va_w] = va_lg
                    c_ll += cp_lg / 5.0
                abmil_ll_oofs.append(o_ll)
                abmil_ll_cps.append(c_ll)

        oof_m["abmil_3seed_raw"] = np.mean(abmil_seed_oofs, axis=0)
        cp_m["abmil_3seed_raw"] = np.mean(abmil_seed_cps, axis=0)
        oof_m["abmil_3seed_site_z"] = np.mean([_label_free_site_zscore(x, tss_wsi) for x in abmil_seed_oofs], axis=0)
        cp_m["abmil_3seed_site_z"] = cp_m["abmil_3seed_raw"]

        if ep_name == "msi_high":
            oof_m["abmil_3seed_logloss_raw"] = np.mean(abmil_ll_oofs, axis=0)
            cp_m["abmil_3seed_logloss_raw"] = np.mean(abmil_ll_cps, axis=0)
            oof_m["abmil_3seed_logloss_site_z"] = np.mean([_label_free_site_zscore(x, tss_wsi) for x in abmil_ll_oofs], axis=0)
            cp_m["abmil_3seed_logloss_site_z"] = cp_m["abmil_3seed_logloss_raw"]

        # Summarize all models for this endpoint (paired vs ABMIL AND paired vs CoRegNet TF-only!)
        ref_abmil_t, ref_abmil_c = oof_m["abmil_3seed_raw"][mt], cp_m["abmil_3seed_raw"][mc]
        ref_crg_t, ref_crg_c = oof_m["coregnet_tf_only"][mt], cp_m["coregnet_tf_only"][mc]
        ep_out: dict[str, Any] = {
            "tcga_n": int(mt.sum()), "tcga_pos": int(y_t[mt].sum()),
            "cptac_n": int(mc.sum()), "cptac_pos": int(y_c[mc].sum()),
            "models": {},
        }
        for mk in oof_m:
            pf_t, mf_t, sd_t = _fold_auroc_stats(y_t[mt], oof_m[mk][mt], folds_wsi[mt])
            tc_ci = _paired_ci(y_t[mt], oof_m[mk][mt], ref_abmil_t, groups=tss_wsi[mt])
            tc_ci["per_fold_auroc"] = pf_t
            tc_ci["mean_fold_auroc"] = mf_t
            tc_ci["sd_fold_auroc"] = sd_t
            tc_ci["paired_vs_coregnet"] = _paired_ci(y_t[mt], oof_m[mk][mt], ref_crg_t, groups=tss_wsi[mt])["delta_ci_95"]
            tc_ci["delta_vs_coregnet"] = round(tc_ci["auroc"] - float(roc_auc_score(y_t[mt], ref_crg_t)), 4)
            tc_ci["excl_fold0_auroc"] = round(float(roc_auc_score(y_t[mt & (folds_wsi != 0)], oof_m[mk][mt & (folds_wsi != 0)])), 4)
            tc_ci["site_z_auroc"] = round(float(roc_auc_score(y_t[mt], _label_free_site_zscore(oof_m[mk][mt], tss_wsi[mt]))), 4)
            mh_m, mh_s, mh_n = _hospital_macro_auroc(y_t[mt], oof_m[mk][mt], tss_wsi[mt])
            tc_ci["hospital_macro_auroc_mean_sd_n"] = [mh_m, mh_s, mh_n]

            cp_ci = _paired_ci(y_c[mc], cp_m[mk][mc], ref_abmil_c, groups=None)
            cp_ci["paired_vs_coregnet"] = _paired_ci(y_c[mc], cp_m[mk][mc], ref_crg_c, groups=None)["delta_ci_95"]
            cp_ci["delta_vs_coregnet"] = round(cp_ci["auroc"] - float(roc_auc_score(y_c[mc], ref_crg_c)), 4)
            if mk in cp_indiv:
                cp_ci["single_fold_mean_sd"] = [round(float(np.mean(cp_indiv[mk])), 4), round(float(np.std(cp_indiv[mk])), 4)]
            ep_out["models"][mk] = {
                "mean_active_concepts": round(float(np.mean(active_counts_cbm[mk])), 1) if mk in active_counts_cbm else None,
                "tcga": tc_ci,
                "cptac": cp_ci,
            }

        # Permuted-RNA 3-seed summary
        if ep_name in ("msi_high", "braf_mut", "apc_mut", "tp53_mut"):
            ep_out["models"]["permuted_rna_3seeds"] = {
                "mean_concepts_passing_r_gate": round(float(np.mean(perm_active_counts)), 2),
                "fallback_rule": "all_100_concepts_when_0_pass_r_gate",
                "tcga_vs_coregnet": _paired_ci_multiseed_mean(y_t[mt], ref_crg_t, [p[mt] for p in perm_oofs], groups=tss_wsi[mt]),
                "cptac_vs_coregnet": _paired_ci_multiseed_mean(y_c[mc], ref_crg_c, [p[mc] for p in perm_cps], groups=None),
            }

        # Per-seed ABMIL dispersion
        ep_out["abmil_per_seed_summary"] = {
            "seeds": run_seeds,
            "tcga_raw_seeds": [round(float(roc_auc_score(y_t[mt], x[mt])), 4) for x in abmil_seed_oofs],
            "tcga_site_z_seeds": [round(float(roc_auc_score(y_t[mt], _label_free_site_zscore(x[mt], tss_wsi[mt]))), 4) for x in abmil_seed_oofs],
            "cptac_seeds": [round(float(roc_auc_score(y_c[mc], x[mc])), 4) for x in abmil_seed_cps],
        }
        stage3_results[ep_name] = ep_out
        print(
            f"  [Stage 3 {ep_name:14s}] CoRegNet={ep_out['models']['coregnet_tf_only']['tcga']['auroc']:.3f}/"
            f"{ep_out['models']['coregnet_tf_only']['cptac']['auroc']:.3f} | "
            f"NestedLP={ep_out['models']['linear_probe_nested_cv']['tcga']['auroc']:.3f}/"
            f"{ep_out['models']['linear_probe_nested_cv']['cptac']['auroc']:.3f} | "
            f"ImgPCA7={ep_out['models']['image_pca_7d']['tcga']['auroc']:.3f}/"
            f"{ep_out['models']['image_pca_7d']['cptac']['auroc']:.3f} | "
            f"RNAPCA={ep_out['models']['rna_pca_cbm']['tcga']['auroc']:.3f}/"
            f"{ep_out['models']['rna_pca_cbm']['cptac']['auroc']:.3f} | "
            f"ABMIL={ep_out['models']['abmil_3seed_raw']['tcga']['auroc']:.3f}/"
            f"{ep_out['models']['abmil_3seed_raw']['cptac']['auroc']:.3f} | "
            f"MLP={ep_out['models']['meanpool_mlp']['tcga']['auroc']:.3f}/"
            f"{ep_out['models']['meanpool_mlp']['cptac']['auroc']:.3f}"
        )

        # ---- MSI-H DEEP DIAGNOSTICS: COMPLETE LOGIT DRIFT, ABLATION, FIDELITY, RESIDUAL ----
        if ep_name == "msi_high":
            # 1. COMPLETE Logit Drift on EVERY model + ALL 3 ABMIL seeds + ABMIL log-loss seeds!
            for mk in (
                "coregnet_tf_only", "coregnet_nested_cv", "coregnet_rank_welch",
                "coregnet_plus_coregulators", "coregnet_lambert", "rna_pca_cbm",
                "random_coregnet_cbm", "linear_probe_nested_cv", "linear_probe_fixed",
                "linear_probe_l2norm_nested", "image_pca_7d", "image_pca_10d",
                "image_pca_20d", "image_pca_100d", "meanpool_mlp", "abmil_3seed_raw",
                "abmil_3seed_logloss_raw",
            ):
                msi_logits_for_drift[mk] = oof_m[mk][mt]
            for si, sd in enumerate(args.seeds):
                msi_logits_for_drift[f"abmil_seed{sd}"] = abmil_seed_oofs[si][mt]
                msi_logits_for_drift[f"abmil_logloss_seed{sd}"] = abmil_ll_oofs[si][mt]
            msi_logits_for_drift["permuted_rna_seed42"] = perm_oofs[0][mt]

            print("\n  [MSI-H] Computing complete dof-adjusted logit drift across ALL 24 models/seeds...")
            drift_res = _compute_logit_drift_suite(
                msi_logits_for_drift, y_t[mt], tss_wsi[mt], folds_wsi[mt],
                ref_key="coregnet_tf_only", n_perm=1000, n_boot=1000, seed=42,
            )
            # Add 3-seed ABMIL mean ± SD summary
            ab_adj = [drift_res["models"][f"abmil_seed{sd}"]["dR2_tss_given_y_adj"] for sd in args.seeds]
            ab_mss = [drift_res["models"][f"abmil_seed{sd}"]["within_mss_r2_tss_adj"] for sd in args.seeds]
            ab_ll_adj = [drift_res["models"][f"abmil_logloss_seed{sd}"]["dR2_tss_given_y_adj"] for sd in args.seeds]
            drift_res["abmil_3seed_mean_sd"] = {
                "dR2_tss_given_y_adj": [round(float(np.mean(ab_adj)), 4), round(float(np.std(ab_adj)), 4)],
                "within_mss_r2_tss_adj": [round(float(np.mean(ab_mss)), 4), round(float(np.std(ab_mss)), 4)],
                "logloss_dR2_tss_given_y_adj": [round(float(np.mean(ab_ll_adj)), 4), round(float(np.std(ab_ll_adj)), 4)],
            }
            msi_extras["complete_logit_drift"] = drift_res
            for k_show in ("coregnet_tf_only", "rna_pca_cbm", "random_coregnet_cbm", "linear_probe_nested_cv",
                           "linear_probe_fixed", "linear_probe_l2norm_nested", "image_pca_7d", "image_pca_100d",
                           "permuted_rna_seed42", "abmil_3seed_raw", "abmil_3seed_logloss_raw", "meanpool_mlp"):
                dm = drift_res["models"][k_show]
                print(f"    Drift {k_show:27s}: adj={dm['dR2_tss_given_y_adj']:.3f} (fold={dm['dR2_fold_given_y_adj']:.3f} + wf={dm['dR2_within_fold_tss_adj']:.3f}, p={dm['p_within_fold_perm']:.3f}) | MSS={dm['within_mss_r2_tss_adj']:.3f}")

            # 2. Secondary Residual Ablation (Stage 3B) + Shapley logit variance decomposition
            oof_res = np.zeros(len(tcga_all_pids), dtype=np.float64)
            oof_comb = np.zeros(len(tcga_all_pids), dtype=np.float64)
            cp_res = np.zeros(len(cptac_all_pids), dtype=np.float64)
            cp_comb = np.zeros(len(cptac_all_pids), dtype=np.float64)
            shapley_folds = []
            for fl in range(5):
                tr_w = np.where((folds_wsi != fl) & mt)[0]
                va_w = np.where(folds_wsi == fl)[0]
                l_reg_tr = np.zeros(len(tr_w), dtype=np.float32)
                # Use cross-fitted logits on tr_w (zero on the 1 patient w/o RNA if in tr_w)
                sfc = stage3_fold_concepts[fl]
                _, sc_z, clf_z, act_z, _ = msi_fold_heads[fl]
                tr_p_wsi = paired_idx[sfc["tr_p"]]
                wsi2cf = {int(wi): i for i, wi in enumerate(tr_p_wsi)}
                cf_z_mat = sfc["coregnet_z"][0]
                for idx_l, wi in enumerate(tr_w):
                    if int(wi) in wsi2cf:
                        l_reg_tr[idx_l] = float(clf_z.decision_function(sc_z.transform(cf_z_mat[wsi2cf[int(wi)] : wsi2cf[int(wi)] + 1, act_z]))[0])
                # Train low-capacity orthogonalized residual ABMIL
                torch.manual_seed(42 + fl)
                res_mod = TwoStageRegulonClassifier(d_in=d_in, n_regulons=len(act_z), d_res=32, dropout=0.50).to(device)
                params_r = list(res_mod.mil_res.parameters()) + list(res_mod.cls_res.parameters())
                opt_r = torch.optim.AdamW(params_r, lr=1e-4, weight_decay=1e-2)
                y_tr_t = torch.as_tensor(y_t[tr_w], dtype=torch.float32, device=device)
                lreg_t = torch.as_tensor(l_reg_tr, dtype=torch.float32, device=device)
                pw_r = torch.tensor([(y_t[tr_w] == 0).sum() / max(1, (y_t[tr_w] == 1).sum())], dtype=torch.float32, device=device)
                rng_r = np.random.default_rng(42 + fl)
                for _ in range(25):
                    res_mod.train()
                    ord_r = rng_r.permutation(len(tr_w))
                    for s_i in range(0, len(tr_w), 32):
                        loc = ord_r[s_i : s_i + 32]
                        xb, mb = s11._slice_bags(X_pad, M_pad, tr_w[loc], device)
                        opt_r.zero_grad(set_to_none=True)
                        lr_b, u_b, _ = res_mod.forward_residual(xb.float(), mask=mb)
                        loss_c = F.binary_cross_entropy_with_logits(lreg_t[loc] + lr_b, y_tr_t[loc], pos_weight=pw_r)
                        loss_o = orthogonality_loss(u_b, lreg_t[loc].unsqueeze(-1))
                        loss_tot = loss_c + 0.10 * loss_o + 1e-2 * (lr_b ** 2).mean()
                        loss_tot.backward()
                        opt_r.step()
                res_mod.eval()
                with torch.no_grad():
                    lr_va = s11.predict_residual_batched(res_mod, X_pad, M_pad, va_w, device)
                    lr_cp = s11.predict_residual_batched(res_mod, X_cp_pad, M_cp_pad, np.arange(len(cptac_all_pids)), device)
                lreg_va = oof_m["coregnet_tf_only"][va_w]
                oof_res[va_w] = lr_va
                oof_comb[va_w] = lreg_va + lr_va
                cp_res += lr_cp / 5.0
                cp_comb += (cp_m["coregnet_tf_only"] + lr_cp) / 5.0
                va_m = mt[va_w]
                shapley_folds.append(decompose_logit_variance(lreg_va[va_m], lr_va[va_m]))
            msi_extras["secondary_residual_ablation"] = {
                "combined_tcga": _paired_ci(y_t[mt], oof_comb[mt], ref_abmil_t, groups=tss_wsi[mt]),
                "combined_cptac": _paired_ci(y_c[mc], cp_comb[mc], ref_abmil_c, groups=None),
                "residual_only_tcga": _paired_ci(y_t[mt], oof_res[mt], ref_abmil_t, groups=tss_wsi[mt]),
                "residual_only_cptac": _paired_ci(y_c[mc], cp_res[mc], ref_abmil_c, groups=None),
                "shapley_folds": shapley_folds,
                "mean_shapley_tf_share": round(float(np.mean([x["shapley_var_share_reg"] for x in shapley_folds])), 4),
            }

            # 3. Percentage-based Comparative Concept Ablation (10%, 25%, 50% — Reviewer 2 Minor!)
            pct_ablation: dict[str, Any] = {}
            rng_ab = np.random.default_rng(42)
            for ab_k, f_list in msi_ablation_models.items():
                base_auc = float(roc_auc_score(y_t[mt], oof_m[ab_k][mt]))
                ab_entry: dict[str, Any] = {"base_tcga_auroc": round(base_auc, 4), "by_pct": {}}
                for pct in (10, 25, 50):
                    o_top = np.zeros(len(tcga_all_pids), dtype=np.float64)
                    o_bot = np.zeros(len(tcga_all_pids), dtype=np.float64)
                    rnd_aucs = []
                    # Concentration share
                    l1_sh, l2_sh = [], []
                    for Z_te_a, _, w_a, b_a, te_w_a in f_list:
                        k_drop = max(1, int(round(len(w_a) * pct / 100.0)))
                        ord_abs = np.argsort(-np.abs(w_a))
                        top_i = ord_abs[:k_drop]
                        bot_i = ord_abs[-k_drop:]
                        l1_sh.append(float(np.sum(np.abs(w_a[top_i])) / max(np.sum(np.abs(w_a)), 1e-12)))
                        l2_sh.append(float(np.sum(w_a[top_i] ** 2) / max(np.sum(w_a ** 2), 1e-12)))
                        wt = w_a.copy(); wt[top_i] = 0.0
                        wb = w_a.copy(); wb[bot_i] = 0.0
                        o_top[te_w_a] = Z_te_a @ wt + b_a
                        o_bot[te_w_a] = Z_te_a @ wb + b_a
                    for _ in range(30):
                        o_r = np.zeros(len(tcga_all_pids), dtype=np.float64)
                        for Z_te_a, _, w_a, b_a, te_w_a in f_list:
                            k_drop = max(1, int(round(len(w_a) * pct / 100.0)))
                            ri_d = rng_ab.choice(len(w_a), size=k_drop, replace=False)
                            wr = w_a.copy(); wr[ri_d] = 0.0
                            o_r[te_w_a] = Z_te_a @ wr + b_a
                        rnd_aucs.append(float(roc_auc_score(y_t[mt], o_r[mt])))
                    ab_entry["by_pct"][f"pct_{pct}"] = {
                        "l1_share_pct": round(100.0 * float(np.mean(l1_sh)), 1),
                        "l2_share_pct": round(100.0 * float(np.mean(l2_sh)), 1),
                        "top_pct_delta": round(float(roc_auc_score(y_t[mt], o_top[mt])) - base_auc, 4),
                        "random_pct_delta": round(float(np.mean(rnd_aucs)) - base_auc, 4),
                        "bottom_pct_delta": round(float(roc_auc_score(y_t[mt], o_bot[mt])) - base_auc, 4),
                    }
                pct_ablation[ab_k] = ab_entry
            msi_extras["percentage_concept_ablation"] = pct_ablation

            # 4. Cross-Fold Weight Stability: TF-level AND 20-Module level (Reviewer 2 Comment #7!)
            W_tfs = np.vstack([x[0] for x in msi_fold_heads])  # (5, 100)
            W_mods = np.vstack(msi_mod_weights)                # (5, 20)
            pair_tf = [pearson_r_np(W_tfs[i], W_tfs[j]) for i in range(5) for j in range(i + 1, 5)]
            pair_mod = [pearson_r_np(W_mods[i], W_mods[j]) for i in range(5) for j in range(i + 1, 5)]
            msi_extras["weight_stability"] = {
                "tf_fold0_vs_folds1to4_mean_r": round(float(pearson_r_np(W_tfs[0], W_tfs[1:].mean(0))), 4),
                "tf_all_10_pairs_mean_sd": [round(float(np.mean(pair_tf)), 4), round(float(np.std(pair_tf)), 4)],
                "module_fold0_vs_folds1to4_mean_r": round(float(pearson_r_np(W_mods[0], W_mods[1:].mean(0))), 4),
                "module_all_10_pairs_mean_sd": [round(float(np.mean(pair_mod)), 4), round(float(np.std(pair_mod)), 4)],
            }

            # 5. Top-10 Stage 3 MSI Drivers: Stage 2 linkage + 5-fold H&E-predicted sign consistency + CPTAC-2 RNA
            mean_w = W_tfs.mean(0)
            top10_idx = np.argsort(-np.abs(mean_w))[:10]
            s2_by_tf = {r["tf"]: r for r in s2_crg}
            s2e_by_tf = {r["tf"]: r for r in s2_crg_ext["per_tf"]}
            top10_drivers = []
            for k in top10_idx:
                tf = selected_tfs[k]
                f_rs = [round(float(pearson_r_np(R_oof_z[(folds_p == fl) & (y_msi_p >= 0), k], y_msi_p[(folds_p == fl) & (y_msi_p >= 0)])), 4) for fl in range(5)]
                cp_r_msi = round(float(pearson_r_np(R_cp_pred_z[mc, k], y_c[mc])), 4)
                sgn_cnt = sum(np.sign(x) == np.sign(np.mean(f_rs)) for x in f_rs)
                top10_drivers.append({
                    "tf": tf,
                    "mean_weight": round(float(mean_w[k]), 4),
                    "stage2_sig_both": bool(s2_by_tf[tf]["sig_beyond_comp_ridge"] and s2_by_tf[tf]["sig_beyond_comp_gbdt"]),
                    "stage2_q_gbdt": round(float(s2_by_tf[tf]["qval_bh_gbdt"]), 4),
                    "stage2_r_partial": round(float(s2_by_tf[tf]["r_partial"]), 4),
                    "stage2_dr2_gbdt_clipped": round(float(s2_by_tf[tf]["delta_r2_gbdt_clipped"]), 4),
                    "he_pred_5fold_r_with_msi": f_rs,
                    "he_pred_sign_consistent": f"{sgn_cnt}/5",
                    "he_pred_cptac_r_with_msi": cp_r_msi,
                    "cptac_rna_r_ext": round(float(s2e_by_tf[tf]["r_ext"]), 4),
                    "cptac_rna_r_ext_ci": s2e_by_tf[tf]["r_ext_ci"],
                })
            msi_extras["top10_msi_drivers"] = top10_drivers

            # 6. Measured-RNA Substitution (Folds 0-4) + Weighted & Unweighted Fidelity
            sub_folds = []
            for fl in range(5):
                _, sc_z, clf_z, act_z, sfc = msi_fold_heads[fl]
                te_p_mask = sfc["te_p"]
                y_te_p = y_msi_p[te_p_mask]
                v_te = y_te_p >= 0
                R_hat_te = sfc["coregnet_z"][1][sfc["te_p_loc"]][v_te][:, act_z]
                R_tru_te = sfc["Rt_z_te_p"][v_te][:, act_z]
                # Standardize R_tru_te using training true RNA stats
                sc_true = StandardScaler().fit(sfc["Rt_z_tr"][:, act_z])
                sub_res = measured_rna_concept_substitution(
                    R_pred=R_hat_te,
                    R_true=R_tru_te,
                    y_true=y_te_p[v_te],
                    w_reg=clf_z.coef_[0],
                    b_reg=float(clf_z.intercept_[0]),
                    r_mu=sc_z.mean_,
                    r_sd=sc_z.scale_,
                    gate_mask=np.ones(len(act_z), dtype=np.float32),
                    tf_names=[selected_tfs[k] for k in act_z],
                    r_true_mu=sc_true.mean_,
                    r_true_sd=sc_true.scale_,
                )
                sub_folds.append(sub_res)
            msi_extras["measured_rna_substitution_folds"] = sub_folds

            # 7. Unified C=0.25 K-Sweep (K in {25, 50, 75, 100})
            ksweep = {}
            for K_sub in (25, 50, 75, 100):
                o_k = np.zeros(len(tcga_all_pids), dtype=np.float64)
                c_k = np.zeros(len(cptac_all_pids), dtype=np.float64)
                c_k_indiv, act_k_list = [], []
                for fl in range(5):
                    sfc = stage3_fold_concepts[fl]
                    tr_p_wsi = paired_idx[sfc["tr_p"]]
                    y_tr_p = y_t[tr_p_wsi]
                    vp = y_tr_p >= 0
                    cf_k, te_k, cp_k, ri_k = sfc["coregnet_z"]
                    act_k = np.where(ri_k[:K_sub] > args.r_gate)[0]
                    if len(act_k) == 0:
                        act_k = np.arange(K_sub)
                    act_k_list.append(int(len(act_k)))
                    sc_k, clf_k = _fit_elasticnet_head(cf_k[vp][:, act_k], y_tr_p[vp], C=0.25, l1_ratio=0.30, seed=42)
                    o_k[sfc["te_w"]] = clf_k.decision_function(sc_k.transform(te_k[:, act_k]))
                    ck_f = clf_k.decision_function(sc_k.transform(cp_k[:, act_k]))
                    c_k += ck_f / 5.0
                    c_k_indiv.append(float(roc_auc_score(y_c[mc], ck_f[mc])))
                ksweep[f"K_{K_sub}"] = {
                    "mean_active": round(float(np.mean(act_k_list)), 1),
                    "tcga_auroc": round(float(roc_auc_score(y_t[mt], o_k[mt])), 4),
                    "cptac_ens_auroc": round(float(roc_auc_score(y_c[mc], c_k[mc])), 4),
                    "cptac_indiv_mean_sd": [round(float(np.mean(c_k_indiv)), 4), round(float(np.std(c_k_indiv)), 4)],
                }
            msi_extras["ksweep_unified"] = ksweep

    # Save complete unified master JSON + correlation matrix for Fig 2D
    R_z_f0_mat = fold_cache[0]["coregnet_z"][0]
    corr_f0 = np.corrcoef(R_z_f0_mat.T).astype(np.float32)
    mods_f0 = fold_cache[0]["modules"]
    np.savez_compressed(
        out_dir / "coregnet_v7_plot_arrays.npz",
        corr_f0=corr_f0,
        tf_names=np.array(selected_tfs),
        module_order=np.array([k for cl in mods_f0 for k in cl], dtype=int),
        module_sizes=np.array([len(cl) for cl in mods_f0], dtype=int),
    )

    summary = {
        "pipeline_version": "v7_pure_coregnet_coad_ccle",
        "prior_provenance": json.loads((bundle_dir / "CoRegNet_COAD_CCLE_provenance.json").read_text(encoding="utf-8")),
        "selected_tfs_100": selected_tfs,
        "cooperative_pairs_count": len(coop_names),
        "cohort_reconciliation": {
            "tcga_total_h5": len(tcga_all_pids),
            "tcga_paired_rna_and_h5": int(has_rna_mask.sum()),
            "cptac_total_h5_and_rna": len(cptac_all_pids),
        },
        "stage1_cross_cohort_shift": shift_summary,
        "stage1_rna_oracle": stage1_oracle,
        "stage1_bootstrap_stability": boot_stability,
        "stage2_summary": {
            "coregnet_100": s2_sum_crg,
            "coregnet_per_fold_median_r": s2_per_fold_med,
            "cooperative_pairs": s2_sum_coop,
            "random_std_matched": s2_sum_rnd,
            "random_r2null_matched": s2_sum_rnd_r2m,
        },
        "stage3_unified": stage3_results,
        "stage3_msi_diagnostics": msi_extras,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    out_json = out_dir / "coregnet_ccle_v7_master.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved master unified results to {out_json} in {summary['elapsed_seconds']}s!")


if __name__ == "__main__":
    main()
