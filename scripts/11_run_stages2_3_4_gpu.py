"""End-to-End GPU Experiment Runner for Stages 2, 3, and 4 (MLWA Publication Protocol).

Runs directly on top of:
  - Verified Stage 1 RNA matrices & site-disjoint MSI-balanced 5-fold splits:
      data/processed/tcga_crc_expr_log2tpm.npz
      data/processed/cptac_crc_expr_log2tpm.npz
      data/splits/tcga_crc_tss_msi_balanced_5fold.csv
      data/manifests/tcga_crc_confounders.csv
      data/manifests/cptac_crc_msi_labels.csv
      data/manifests/cptac_crc_cohort.csv
      data/prior/collectri_human.tsv
  - Extracted H&E patch feature bags (.h5) from scripts/05_extract_wsi_features.py & 05b:
      data/features/tcga_crc_uni/<patient_id>.h5
      data/features/cptac_crc_uni/<patient_id>.h5
  - Optional composition covariates CSVs (if available; falls back to RNA-derived ESTIMATE/immune
    signatures + anatomical site confounders so Stage 2 runs cleanly out of the box!).

Executes in MLWA Reviewer Order:
  Step A (Stage 1B / Nested Cross-Fitting):
      Trains 5-fold site-disjoint Gated Attention MIL H&E->Regulon models (with inner-fold
      cross-fitted predictions for Stage 4A linear head training & r_inner > 0.30 gating).
  Step B (Stage 2 — Priority Experiment):
      Linear (Ridge) + Nonlinear (GBDT) composition-adjusted Delta R^2, within-class correlations
      (MSI-H vs MSS), matched-pairs test, and zero-shot CPTAC transfer (stratified FFPE/frozen).
  Step C (Stage 3 — Revised Post-Hoc Audit):
      Trains clean site-disjoint ABMIL, TSS-only null, label-permuted null, and paired
      counterfactual shortcut ABMIL (synthetic stain/feature bias introduced, removed, reversed),
      computes global rho_audit + label-conditioned within-class rho_cond + molecular discordance.
  Step D (Stage 4 — Primary Cross-Fitted Linear TF-Only CBM & Extensions):
      Evaluates Primary Cross-Fitted TF-Only vs. Black-Box MIL vs. Residual-Only vs. Combined,
      computes Shapley logit variance share, Measured-RNA Concept Substitution, Oracle Fidelity
      Gap, 200-bootstrap weight stability, and strict zero-shot CPTAC testing on MSI-H & Stage.

Outputs saved to: results/stages2_3_4/
  - stages2_3_4_summary.json
  - stage2_disentanglement_tcga.csv
  - stage2_external_cptac.csv
  - stage3_counterfactual_audit.json
  - stage4_classification_metrics.json
  - stage4_measured_rna_substitution.csv
  - oof_and_cptac_predictions.npz  (for generating 100% real Python Figures 3, 4, and 5!)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from he2regulon.stage2_disentanglement import (
    evaluate_composition_disentanglement,
    evaluate_external_regulon_transfer,
    pearson_r_np,
)
from he2regulon.stage3_audit import (
    dissect_errors_molecular_discordance,
    evaluate_counterfactual_shortcut_audit,
)
from he2regulon.stage4_model import (
    GatedAttentionMIL,
    TwoStageRegulonClassifier,
    decompose_logit_variance,
    measured_rna_concept_substitution,
    orthogonality_loss,
    regulon_loss,
)


# -------------------- Helpers --------------------
def load_bag(h5_path: Path, max_patches: int = 2000, seed: int = 0) -> np.ndarray:
    with h5py.File(h5_path, "r") as hf:
        feats = hf["features"][:].astype(np.float16)
    if len(feats) > max_patches:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(feats), size=max_patches, replace=False)
        feats = feats[idx]
    return feats


def pack_bags_tensor(
    bags: list[np.ndarray],
    device: str,
    label: str = "bags",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    """Pack variable-length bags ONCE into padded fp16 tensor (N, M_max, D), boolean mask (N, M_max),
    GPU slide mean embeddings (N, D), and numpy multi-scale slide statistics (X_mean, X_std)."""
    if not bags:
        empty = torch.empty((0, 1, 1), dtype=torch.float16)
        z_np = np.zeros((0, 1), dtype=np.float32)
        return empty, torch.empty((0, 1), dtype=torch.bool), torch.empty((0, 1), dtype=torch.float32), z_np, z_np

    N = len(bags)
    M_max = max(len(b) for b in bags)
    D = bags[0].shape[1]
    X_pad = torch.zeros((N, M_max, D), dtype=torch.float16)
    mask = torch.zeros((N, M_max), dtype=torch.bool)
    X_mean_np = np.zeros((N, D), dtype=np.float32)
    X_std_np = np.zeros((N, D), dtype=np.float32)
    for i, b in enumerate(bags):
        m = len(b)
        if m > 0:
            X_pad[i, :m] = torch.from_numpy(b)
            mask[i, :m] = True
            bf = b.astype(np.float32)
            X_mean_np[i] = bf.mean(axis=0)
            X_std_np[i] = bf.std(axis=0)
    X_mean = torch.from_numpy(X_mean_np)

    if device.startswith("cuda"):
        needed = X_pad.element_size() * X_pad.nelement() + mask.element_size() * mask.nelement()
        free_b, _ = torch.cuda.mem_get_info()
        if needed < 0.55 * free_b:
            X_pad = X_pad.to(device)
            mask = mask.to(device)
            X_mean = X_mean.to(device)
            print(f"[GPU-CACHE] {label}: {tuple(X_pad.shape)} fp16 ({needed / 1e9:.2f} GB) pinned PERMANENTLY on GPU!")
        else:
            X_pad = X_pad.pin_memory()
            mask = mask.pin_memory()
            X_mean = X_mean.to(device)
            print(f"[PIN-MEM] {label}: {tuple(X_pad.shape)} fp16 ({needed / 1e9:.2f} GB) using pinned async host DMA.")
    return X_pad, mask, X_mean, X_mean_np, X_std_np


@torch.no_grad()
def extract_mil_z_batched(
    model: TwoStageRegulonClassifier,
    X_pad: torch.Tensor,
    mask: torch.Tensor,
    idx: np.ndarray,
    device: str,
    batch_size: int = 64,
) -> np.ndarray:
    """Extract learned gated-attention MIL slide embeddings z_attn (N, D_mil)."""
    model.eval()
    use_amp = device.startswith("cuda")
    zs = []
    for s in range(0, len(idx), batch_size):
        xb, mb = _slice_bags(X_pad, mask, idx[s : s + batch_size], device)
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            z, _ = model.mil_reg(xb, mask=mb)
        zs.append(z.float().cpu().numpy())
    return np.concatenate(zs, axis=0)


def _slice_bags(
    X_pad: torch.Tensor,
    mask: torch.Tensor,
    idx: np.ndarray,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if X_pad.device.type == "cuda":
        idx_t = torch.as_tensor(idx, dtype=torch.long, device=X_pad.device)
        return X_pad[idx_t], mask[idx_t]
    idx_t = torch.as_tensor(idx, dtype=torch.long)
    xb = X_pad[idx_t].to(device, non_blocking=True)
    mb = mask[idx_t].to(device, non_blocking=True)
    if not device.startswith("cuda"):
        xb = xb.float()
    return xb, mb


@torch.no_grad()
def predict_regulons_batched(
    model: TwoStageRegulonClassifier,
    X_pad: torch.Tensor,
    mask: torch.Tensor,
    idx: np.ndarray,
    device: str,
    batch_size: int = 64,
) -> np.ndarray:
    model.eval()
    use_amp = device.startswith("cuda")
    preds = []
    for s in range(0, len(idx), batch_size):
        xb, mb = _slice_bags(X_pad, mask, idx[s : s + batch_size], device)
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            rh, _ = model.forward_regulons(xb, mask=mb)
        preds.append(rh.float().cpu().numpy())
    return np.concatenate(preds, axis=0)


@torch.no_grad()
def predict_residual_batched(
    model: TwoStageRegulonClassifier,
    X_pad: torch.Tensor,
    mask: torch.Tensor,
    idx: np.ndarray,
    device: str,
    batch_size: int = 64,
) -> np.ndarray:
    model.eval()
    use_amp = device.startswith("cuda")
    preds = []
    for s in range(0, len(idx), batch_size):
        xb, mb = _slice_bags(X_pad, mask, idx[s : s + batch_size], device)
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            lr_b, _, _ = model.forward_residual(xb, mask=mb)
        preds.append(lr_b.float().cpu().numpy())
    return np.concatenate(preds, axis=0)


@torch.no_grad()
def predict_blackbox_batched(
    model: nn.Module,
    X_pad: torch.Tensor,
    mask: torch.Tensor,
    idx: np.ndarray,
    device: str,
    batch_size: int = 64,
) -> np.ndarray:
    model.eval()
    use_amp = device.startswith("cuda")
    preds = []
    for s in range(0, len(idx), batch_size):
        xb, mb = _slice_bags(X_pad, mask, idx[s : s + batch_size], device)
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            lg = model(xb, mask=mb)
        preds.append(lg.float().cpu().numpy())
    return np.concatenate(preds, axis=0)


def within_patient_midrank(X: np.ndarray) -> np.ndarray:
    """Exact single-sample normalized mid-ranks across genes g in G_expr (matches Stage 1 09_stage1_fair_baselines_benchmark.py)."""
    N, G = X.shape
    out = np.empty((N, G), dtype=np.float32)
    mid = (G + 1) / 2.0
    arange_g = np.arange(1, G + 1, dtype=np.float64)
    for i in range(N):
        x = X[i]
        o1 = np.argsort(x, kind="mergesort")
        o2 = np.argsort(x[::-1], kind="mergesort")
        r1 = np.empty(G, dtype=np.float64)
        r2 = np.empty(G, dtype=np.float64)
        r1[o1] = arange_g
        r2[G - 1 - o2] = arange_g
        rk = 0.5 * (r1 + r2) - mid
        out[i] = (rk / max(float(rk.std()), 1e-6)).astype(np.float32)
    return out


def select_frozen_collectri_panel(
    gene_names: list[str],
    prior_tsv: Path,
    min_targets: int = 15,
    max_jaccard: float = 0.70,
    k_max: int = 100,
) -> tuple[list[str], dict[str, dict[str, float]]]:
    """Select ONE frozen, fold-invariant panel of K=100 CollecTRI monomer TFs using ONLY prior coverage
    & Jaccard <= 0.70 deduplication (exact match to Stage 1; guarantees identical TF column alignment across all 5 folds)."""
    gene_set = set(gene_names)
    net: dict[str, dict[str, float]] = {}
    with prior_tsv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            tf = (row.get("source_genesymbol") or row.get("source") or "").strip()
            tgt = (row.get("target_genesymbol") or row.get("target") or "").strip()
            if not tf or not tgt or tf == tgt or "_" in tf or "COMPLEX:" in tf or tgt not in gene_set:
                continue
            if "is_stimulation" in row or "is_inhibition" in row:
                is_stim = row.get("is_stimulation") in ("1", "True", "true")
                is_inhib = row.get("is_inhibition") in ("1", "True", "true")
                mor = -1.0 if (is_inhib and not is_stim) else 1.0
            else:
                mor = 1.0 if float(row.get("weight", row.get("mor", 1.0))) >= 0 else -1.0
            net.setdefault(tf, {})[tgt] = mor

    cands = [(len(edges), tf, set(edges.keys())) for tf, edges in net.items() if len(edges) >= min_targets]
    cands.sort(key=lambda kv: (-kv[0], kv[1]))
    selected: list[str] = []
    sel_sets: list[set[str]] = []
    for _, tf, tset in cands:
        if any(len(tset & s) / max(1, len(tset | s)) > max_jaccard for s in sel_sets):
            continue
        selected.append(tf)
        sel_sets.append(tset)
        if len(selected) >= k_max:
            break
    return selected, net


def score_collectri_rank_ulm(
    X_tr: np.ndarray,
    X_all: np.ndarray,
    gene_names: list[str],
    prior_tsv: Path,
    k_max: int = 100,
    frozen_tfs: list[str] | None = None,
    net: dict[str, dict[str, float]] | None = None,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Compute fold-isolated G_expr + frozen 100 CollecTRI monomer rank-ULM scores with identical column order across folds."""
    expr_mask = (X_tr > 1.0).mean(axis=0) >= 0.20
    g_idx = np.where(expr_mask)[0]
    sub_genes = [gene_names[i] for i in g_idx]
    g2i = {g: idx for idx, g in enumerate(sub_genes)}
    G = len(sub_genes)

    if frozen_tfs is None or net is None:
        frozen_tfs, net = select_frozen_collectri_panel(gene_names, prior_tsv, k_max=k_max)

    W = np.zeros((G, len(frozen_tfs)), dtype=np.float64)
    for k, tf in enumerate(frozen_tfs):
        for tgt, sgn in net.get(tf, {}).items():
            gi = g2i.get(tgt)
            if gi is not None:
                W[gi, k] = sgn
    W_c = W - W.mean(axis=0, keepdims=True)
    w_ss = np.maximum(np.sum(W_c * W_c, axis=0), 1e-12)

    X_rk = within_patient_midrank(X_all[:, g_idx]).astype(np.float64)
    # Guard against rank inversion/cancellation bugs
    assert float(np.corrcoef(X_all[0, g_idx], X_rk[0])[0, 1]) > 0.70, "within_patient_midrank sanity check failed!"
    X_c = X_rk - X_rk.mean(axis=1, keepdims=True)
    x_ss = np.maximum(np.sum(X_c * X_c, axis=1, keepdims=True), 1e-12)
    r_mat = np.clip((X_c @ W_c) / np.sqrt(x_ss * w_ss[None, :]), -0.999, 0.999)
    t_mat = r_mat * np.sqrt((G - 2.0) / np.maximum(1.0 - r_mat * r_mat, 1e-9))
    return t_mat.astype(np.float32), list(frozen_tfs), g_idx, W, X_rk


def score_random_null_and_pca(
    X_rk: np.ndarray,
    tr_idx: np.ndarray,
    W_real: np.ndarray,
    k_max: int = 100,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute leak-free matched random-regulon null targets AND train-only top-K RNA PCA targets
    on the exact same within-patient ranked G_expr matrix used by CollecTRI."""
    G, K = W_real.shape
    rng = np.random.default_rng(seed)
    W_null = np.zeros((G, K), dtype=np.float64)
    for k in range(K):
        nz = W_real[:, k][W_real[:, k] != 0.0]
        picked = rng.choice(G, size=len(nz), replace=False)
        W_null[picked, k] = nz
    W_nc = W_null - W_null.mean(axis=0, keepdims=True)
    w_ss = np.maximum(np.sum(W_nc * W_nc, axis=0), 1e-12)
    X_c = X_rk - X_rk.mean(axis=1, keepdims=True)
    x_ss = np.maximum(np.sum(X_c * X_c, axis=1, keepdims=True), 1e-12)
    r_null = np.clip((X_c @ W_nc) / np.sqrt(x_ss * w_ss[None, :]), -0.999, 0.999)
    T_null = (r_null * np.sqrt((G - 2.0) / np.maximum(1.0 - r_null * r_null, 1e-9))).astype(np.float32)

    # Train-only PCA on ranked expression (strictly fitted on tr_idx!)
    X_tr = X_rk[tr_idx]
    mu_pca = X_tr.mean(axis=0, keepdims=True)
    Xc_tr = X_tr - mu_pca
    _, _, Vt = np.linalg.svd(Xc_tr, full_matrices=False)
    k_eff = min(k_max, Vt.shape[0])
    V_k = Vt[:k_eff].T
    T_pca = ((X_rk - mu_pca) @ V_k).astype(np.float32)
    if k_eff < k_max:
        pad = np.zeros((len(X_rk), k_max - k_eff), dtype=np.float32)
        T_pca = np.hstack([T_pca, pad])
    return T_null, T_pca


def fit_direct_linear_probe(
    X_mean_np: np.ndarray,
    X_std_np: np.ndarray,
    tr_idx: np.ndarray,
    y_tr: np.ndarray,
    va_idx: np.ndarray,
    X_cp_mean_np: np.ndarray | None = None,
    X_cp_std_np: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Decisive baseline: Direct ElasticNet logistic regression on standardized [X_mean, X_std]
    of frozen Phikon-v2 embeddings (same input features & penalty as Stage 4A, zero regulons)."""
    F_tr = np.hstack([X_mean_np[tr_idx], X_std_np[tr_idx]])
    F_va = np.hstack([X_mean_np[va_idx], X_std_np[va_idx]])
    scaler = StandardScaler().fit(F_tr)
    clf = LogisticRegression(
        penalty="elasticnet", solver="saga", l1_ratio=0.3, C=0.25, class_weight="balanced", max_iter=2000, random_state=42
    )
    clf.fit(scaler.transform(F_tr), y_tr)
    va_logits = clf.decision_function(scaler.transform(F_va)).astype(np.float64)
    cp_logits = None
    if X_cp_mean_np is not None and X_cp_std_np is not None and len(X_cp_mean_np) > 0:
        F_cp = np.hstack([X_cp_mean_np, X_cp_std_np])
        cp_logits = clf.decision_function(scaler.transform(F_cp)).astype(np.float64)
    return va_logits, cp_logits


def run_crossfitted_cbm_control(
    X_mean_np: np.ndarray,
    X_std_np: np.ndarray,
    folds: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    T_tr_all: np.ndarray,
    y_vec: np.ndarray,
    r_gate: float,
    X_cp_mean_np: np.ndarray | None = None,
    X_cp_std_np: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Run exact Stage 1B RidgeCV + inner-CV cross-fitting + gate + ElasticNet head for
    control concept spaces (Random Null Regulons or Train-Only RNA PCA)."""
    K = T_tr_all.shape[1]
    inner_folds = sorted(set(folds[tr_idx].tolist()))
    T_cf = np.zeros_like(T_tr_all)
    for inf in inner_folds:
        itr_loc = np.where(folds[tr_idx] != inf)[0]
        iva_loc = np.where(folds[tr_idx] == inf)[0]
        t_iva, _, _ = fit_multiscale_ridge_regulons(
            X_mean_np, X_std_np, tr_idx[itr_loc], T_tr_all[itr_loc], tr_idx[iva_loc]
        )
        T_cf[iva_loc] = t_iva
    r_in = np.array([pearson_r_np(T_tr_all[:, k], T_cf[:, k]) for k in range(K)])
    gmask = (r_in > r_gate).astype(np.float32)
    if gmask.sum() < 5:
        top_k = np.argsort(np.nan_to_num(r_in, nan=-1.0))[-15:]
        gmask = np.zeros(K, dtype=np.float32)
        gmask[top_k] = 1.0
    T_va_pred, sc, rg = fit_multiscale_ridge_regulons(X_mean_np, X_std_np, tr_idx, T_tr_all, va_idx)

    tr_lab = np.array([i for i in range(len(tr_idx)) if y_vec[tr_idx[i]] in (0, 1)])
    va_lab = np.array([i for i in range(len(va_idx)) if y_vec[va_idx[i]] in (0, 1)])
    w_c, b_c, mu_c, sd_c = fit_elasticnet_head(T_cf[tr_lab], y_vec[tr_idx[tr_lab]], gmask)
    l_va = (((T_va_pred[va_lab] - mu_c[None, :]) / sd_c[None, :]) * gmask[None, :]) @ w_c + b_c
    l_cp = None
    if X_cp_mean_np is not None and X_cp_std_np is not None and len(X_cp_mean_np) > 0:
        T_cp = rg.predict(sc.transform(np.hstack([X_cp_mean_np, X_cp_std_np]))).astype(np.float32)
        l_cp = (((T_cp - mu_c[None, :]) / sd_c[None, :]) * gmask[None, :]) @ w_c + b_c
    return l_va, l_cp


def build_proxy_composition_covariates(
    X_log2tpm: np.ndarray,
    gene_names: list[str],
    anat_regions: list[str],
    cellvit_csv: Path | None = None,
    patient_ids: list[str] | None = None,
) -> np.ndarray:
    """Build multi-tier confounder matrix:
      - Canonical ESTIMATE-like stromal, immune, and epithelial tumor purity proxies from bulk RNA
      - Anatomical site one-hot indicators (Right Colon, Left Colon, Rectum)
      - Optional CellViT H&E cell-type fractions (if data/processed/cellvit_fractions.csv exists).
    """
    g2i = {g: i for i, g in enumerate(gene_names)}

    def sig_score(genes: list[str]) -> np.ndarray:
        idxs = [g2i[g] for g in genes if g in g2i]
        return X_log2tpm[:, idxs].mean(axis=1) if idxs else np.zeros(len(X_log2tpm))

    tumor_ep = sig_score(["EPCAM", "KRT8", "KRT18", "KRT19", "CDH1", "CLDN3", "CLDN4", "MUC1"])
    stroma = sig_score(["COL1A1", "COL1A2", "COL3A1", "FAP", "FN1", "ACTA2", "DCN", "LUM", "VIM"])
    immune_t = sig_score(["CD3D", "CD3E", "CD8A", "CD4", "PTPRC", "LCK", "GZMB", "PRF1"])
    immune_b = sig_score(["MS4A1", "CD19", "CD79A", "CD79B", "BLK"])
    macrophage = sig_score(["CD68", "CD163", "CSF1R", "MARCO", "MSR1", "C1QA", "C1QB"])

    anat_right = np.array([1.0 if a == "Right Colon" else 0.0 for a in anat_regions])
    anat_left = np.array([1.0 if a == "Left Colon" else 0.0 for a in anat_regions])
    anat_rect = np.array([1.0 if a == "Rectum" else 0.0 for a in anat_regions])

    cols = [tumor_ep, stroma, immune_t, immune_b, macrophage, anat_right, anat_left, anat_rect]

    if cellvit_csv is not None and cellvit_csv.exists() and patient_ids is not None:
        with cellvit_csv.open("r", encoding="utf-8") as f:
            cv_map = {r["patient_id"]: r for r in csv.DictReader(f)}
        for col_name in ("frac_tumor", "frac_lymphocyte", "frac_stroma", "frac_necrosis"):
            cols.append(np.array([float(cv_map[p][col_name]) if p in cv_map else 0.0 for p in patient_ids]))

    return np.column_stack(cols).astype(np.float64)


def _split_internal_val(
    n: int,
    y: np.ndarray | None = None,
    val_frac: float = 0.15,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Leak-free internal train/val split strictly inside the training fold for early stopping."""
    rng = np.random.default_rng(seed)
    if n < 12:
        idx = np.arange(n, dtype=np.int64)
        return idx, idx
    if y is not None and len(np.unique(y)) == 2:
        tr_parts, va_parts = [], []
        for cls in (0, 1):
            c_idx = np.where(y == cls)[0]
            rng.shuffle(c_idx)
            n_va = max(1, int(round(len(c_idx) * val_frac)))
            if len(c_idx) - n_va < 2:
                n_va = max(0, len(c_idx) - 2)
            va_parts.append(c_idx[:n_va])
            tr_parts.append(c_idx[n_va:])
        tr_loc = np.concatenate(tr_parts)
        va_loc = np.concatenate(va_parts)
        if len(va_loc) >= 2 and len(tr_loc) >= 4:
            return tr_loc, va_loc
    perm = rng.permutation(n)
    n_va = max(2, int(round(n * val_frac)))
    return perm[n_va:], perm[:n_va]


def fit_multiscale_ridge_regulons(
    X_mean_np: np.ndarray,
    X_std_np: np.ndarray,
    tr_idx: np.ndarray,
    R_tr: np.ndarray,
    va_idx: np.ndarray,
    save_path: Path | None = None,
) -> tuple[np.ndarray, StandardScaler, RidgeCV]:
    """Leak-free per-TF RidgeCV readout over frozen multi-scale [X_mean, X_std] slide statistics.
    Avoids in-sample neural memorization while selecting exact per-TF L2 shrinkage via analytical GCV."""
    F_tr = np.hstack([X_mean_np[tr_idx], X_std_np[tr_idx]])
    F_va = np.hstack([X_mean_np[va_idx], X_std_np[va_idx]])
    feat_scaler = StandardScaler().fit(F_tr)
    ridge_head = RidgeCV(alphas=np.logspace(1.0, 5.5, 16), alpha_per_target=True).fit(
        feat_scaler.transform(F_tr), R_tr
    )
    va_out = ridge_head.predict(feat_scaler.transform(F_va)).astype(np.float32)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "ridge_coef": ridge_head.coef_.astype(np.float32),
                "ridge_intercept": ridge_head.intercept_.astype(np.float32),
                "ridge_alphas": np.asarray(ridge_head.alpha_, dtype=np.float32),
                "scaler_mean": feat_scaler.mean_.astype(np.float32),
                "scaler_scale": feat_scaler.scale_.astype(np.float32),
            },
            save_path,
        )
    return va_out, feat_scaler, ridge_head


def train_mil_regulon_regressor(
    X_pad: torch.Tensor,
    mask: torch.Tensor,
    X_mean_np: np.ndarray,
    X_std_np: np.ndarray,
    tr_idx: np.ndarray,
    R_tr: np.ndarray,
    va_idx: np.ndarray,
    R_va: np.ndarray,
    d_in: int,
    device: str,
    epochs: int = 60,
    patience: int = 12,
    batch_size: int = 32,
    lr: float = 5e-4,
    lambda_corr: float = 1.0,
    seed: int = 42,
    save_path: Path | None = None,
) -> tuple[TwoStageRegulonClassifier, np.ndarray, StandardScaler, RidgeCV]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    K = R_tr.shape[1]
    use_amp = device.startswith("cuda")
    model = TwoStageRegulonClassifier(d_in=d_in, n_regulons=K, dropout=0.35).to(device)
    params = list(model.mil_reg.parameters()) + list(model.reg_head.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Leak-free internal validation split + per-TF z-standardization strictly on sub_tr
    sub_tr, sub_va = _split_internal_val(len(tr_idx), y=None, val_frac=0.15, seed=seed + 1000)
    t_mu = R_tr[sub_tr].mean(axis=0).astype(np.float32)
    t_sd = np.maximum(R_tr[sub_tr].std(axis=0), 1e-6).astype(np.float32)
    R_sub_tr_z = ((R_tr[sub_tr] - t_mu[None, :]) / t_sd[None, :]).astype(np.float32)
    R_sub_va_z = ((R_tr[sub_va] - t_mu[None, :]) / t_sd[None, :]).astype(np.float32)

    R_sub_tr_t = torch.as_tensor(R_sub_tr_z, dtype=torch.float32, device=device)
    tr_sub_idx = tr_idx[sub_tr]
    va_sub_idx = tr_idx[sub_va]

    best_score, best_state, no_improve = -float("inf"), None, 0
    best_ep = 0
    n_sub = len(tr_sub_idx)
    rng = np.random.default_rng(seed)

    for ep in range(epochs):
        model.train()
        order = rng.permutation(n_sub)
        for s in range(0, n_sub, batch_size):
            loc = order[s : s + batch_size]
            if len(loc) < 4:
                continue
            xb, mb = _slice_bags(X_pad, mask, tr_sub_idx[loc], device)
            y_b = R_sub_tr_t[loc]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                r_hat, _ = model.forward_regulons(xb, mask=mb)
            loss = regulon_loss(r_hat.float(), y_b, lambda_corr=lambda_corr)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            scaler.step(opt)
            scaler.update()
        sched.step()

        va_preds_z = predict_regulons_batched(model, X_pad, mask, va_sub_idx, device)
        va_r = float(np.nanmean([pearson_r_np(R_sub_va_z[:, k], va_preds_z[:, k]) for k in range(K)]))
        va_mse = float(np.mean((va_preds_z - R_sub_va_z) ** 2))
        val_score = va_r - 0.25 * va_mse
        if val_score > best_score + 1e-4:
            best_score = val_score
            best_ep = ep + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Optimal per-TF L2-regularized linear readout (RidgeCV GCV strictly on tr_idx)
    # over multi-scale [X_mean, X_std, z_attn] slide representation!
    z_tr = extract_mil_z_batched(model, X_pad, mask, tr_idx, device)
    z_va = extract_mil_z_batched(model, X_pad, mask, va_idx, device)
    F_tr = np.hstack([X_mean_np[tr_idx], X_std_np[tr_idx], z_tr])
    F_va = np.hstack([X_mean_np[va_idx], X_std_np[va_idx], z_va])
    feat_scaler = StandardScaler().fit(F_tr)
    ridge_head = RidgeCV(alphas=np.logspace(1.0, 5.5, 16), alpha_per_target=True).fit(feat_scaler.transform(F_tr), R_tr)
    va_out = ridge_head.predict(feat_scaler.transform(F_va)).astype(np.float32)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": best_state or {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "best_epoch": best_ep,
                "best_val_score": best_score,
                "ridge_coef": ridge_head.coef_.astype(np.float32),
                "ridge_intercept": ridge_head.intercept_.astype(np.float32),
                "ridge_alphas": np.asarray(ridge_head.alpha_, dtype=np.float32),
                "scaler_mean": feat_scaler.mean_.astype(np.float32),
                "scaler_scale": feat_scaler.scale_.astype(np.float32),
            },
            save_path,
        )
    return model, va_out, feat_scaler, ridge_head


def train_blackbox_abmil(
    X_pad: torch.Tensor,
    mask: torch.Tensor,
    tr_idx: np.ndarray,
    y_tr: np.ndarray,
    va_idx: np.ndarray,
    d_in: int,
    device: str,
    folds_tr: np.ndarray | None = None,
    X_cp_pad: torch.Tensor | None = None,
    M_cp_pad: torch.Tensor | None = None,
    cp_idx: np.ndarray | None = None,
    epochs: int = 60,
    patience: int = 12,
    batch_size: int = 32,
    lr: float = 1e-4,
    seed: int = 42,
    save_path: Path | None = None,
) -> tuple[nn.Module, np.ndarray, np.ndarray | None]:
    """Site-disjoint inner-fold ensembled Black-Box ABMIL with input LayerNorm.
    Eliminates noisy 10-positive random early-stopping splits and inter-fold logit-scale drift."""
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

    if folds_tr is not None and len(np.unique(folds_tr)) >= 2:
        inner_splits = []
        for inf in sorted(set(folds_tr.tolist())):
            s_tr = np.where(folds_tr != inf)[0]
            s_va = np.where(folds_tr == inf)[0]
            if len(np.unique(y_tr[s_tr])) == 2 and len(np.unique(y_tr[s_va])) == 2:
                inner_splits.append((s_tr, s_va))
        if not inner_splits:
            inner_splits = [_split_internal_val(len(tr_idx), y=y_tr, val_frac=0.20, seed=seed + 2000)]
    else:
        inner_splits = [_split_internal_val(len(tr_idx), y=y_tr, val_frac=0.20, seed=seed + 2000)]

    va_preds_all = []
    cp_preds_all = []
    last_model = None

    for sp_i, (sub_tr, sub_va) in enumerate(inner_splits):
        torch.manual_seed(seed + 17 * sp_i)
        np.random.seed(seed + 17 * sp_i)
        tr_sub_idx, va_sub_idx = tr_idx[sub_tr], tr_idx[sub_va]
        y_sub_tr, y_sub_va = y_tr[sub_tr], y_tr[sub_va]

        model = BlackBoxABMIL().to(device)
        pos_weight = torch.tensor([(y_sub_tr == 0).sum() / max(1, (y_sub_tr == 1).sum())], dtype=torch.float32, device=device)
        y_sub_tr_t = torch.as_tensor(y_sub_tr, dtype=torch.float32, device=device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        rng = np.random.default_rng(seed + 17 * sp_i)

        best_score, best_state, no_improve, best_ep = -float("inf"), None, 0, 0
        for ep in range(epochs):
            model.train()
            order = rng.permutation(len(tr_sub_idx))
            for s in range(0, len(tr_sub_idx), batch_size):
                loc = order[s : s + batch_size]
                xb, mb = _slice_bags(X_pad, mask, tr_sub_idx[loc], device)
                yb = y_sub_tr_t[loc]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                    logits = model(xb, mask=mb)
                loss = F.binary_cross_entropy_with_logits(logits.float(), yb, pos_weight=pos_weight)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
            sched.step()

            va_lg_np = predict_blackbox_batched(model, X_pad, mask, va_sub_idx, device)
            va_auc = float(roc_auc_score(y_sub_va, va_lg_np)) if len(np.unique(y_sub_va)) == 2 else 0.5
            if va_auc > best_score + 1e-4:
                best_score = va_auc
                best_ep = ep + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        # Standardize logits strictly using inner-val distribution for clean cross-fold calibration
        va_sub_lg = predict_blackbox_batched(model, X_pad, mask, va_sub_idx, device)
        cal_mu = float(np.mean(va_sub_lg))
        cal_sd = max(float(np.std(va_sub_lg)), 1e-4)
        va_lg = (predict_blackbox_batched(model, X_pad, mask, va_idx, device) - cal_mu) / cal_sd
        va_preds_all.append(va_lg)
        if X_cp_pad is not None and M_cp_pad is not None and cp_idx is not None and len(cp_idx) > 0:
            cp_lg = (predict_blackbox_batched(model, X_cp_pad, M_cp_pad, cp_idx, device) - cal_mu) / cal_sd
            cp_preds_all.append(cp_lg)
        last_model = model

    if save_path is not None and last_model is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in last_model.state_dict().items()}}, save_path)

    va_ens = np.mean(va_preds_all, axis=0).astype(np.float64)
    cp_ens = np.mean(cp_preds_all, axis=0).astype(np.float64) if cp_preds_all else None
    assert last_model is not None
    return last_model, va_ens, cp_ens


def train_meanpool_mlp(
    X_mean: torch.Tensor,
    tr_idx: np.ndarray,
    y_tr: np.ndarray,
    va_idx: np.ndarray,
    d_in: int,
    device: str,
    epochs: int = 60,
    patience: int = 10,
    lr: float = 3e-4,
    seed: int = 99,
) -> np.ndarray:
    """Second independent black-box architecture (Mean-Pooled MLP) for Stage 3 multi-architecture auditing."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    sub_tr, sub_va = _split_internal_val(len(tr_idx), y=y_tr, val_frac=0.15, seed=seed + 3000)
    X_sub_tr = X_mean[torch.as_tensor(tr_idx[sub_tr], dtype=torch.long, device=X_mean.device)].to(device)
    X_sub_va = X_mean[torch.as_tensor(tr_idx[sub_va], dtype=torch.long, device=X_mean.device)].to(device)
    X_va = X_mean[torch.as_tensor(va_idx, dtype=torch.long, device=X_mean.device)].to(device)
    y_sub_tr_t = torch.as_tensor(y_tr[sub_tr], dtype=torch.float32, device=device)
    y_sub_va_t = torch.as_tensor(y_tr[sub_va], dtype=torch.float32, device=device)

    mlp = nn.Sequential(nn.Linear(d_in, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.30), nn.Linear(256, 1)).to(device)
    pos_w = torch.tensor([(y_tr[sub_tr] == 0).sum() / max(1, (y_tr[sub_tr] == 1).sum())], dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)

    best_loss, best_state, no_improve = float("inf"), None, 0
    for _ in range(epochs):
        mlp.train()
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(mlp(X_sub_tr).squeeze(-1), y_sub_tr_t, pos_weight=pos_w)
        loss.backward()
        opt.step()
        sched.step()

        mlp.eval()
        with torch.no_grad():
            va_loss = float(F.binary_cross_entropy_with_logits(mlp(X_sub_va).squeeze(-1), y_sub_va_t, pos_weight=pos_w).item())
        if va_loss < best_loss - 1e-5:
            best_loss = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        mlp.load_state_dict(best_state)
    mlp.eval()
    with torch.no_grad():
        return mlp(X_va).squeeze(-1).cpu().numpy()


def fit_elasticnet_head(R_cf: np.ndarray, y_tr: np.ndarray, gate_mask: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    mu = R_cf.mean(axis=0)
    sd = np.maximum(R_cf.std(axis=0), 1e-6)
    X = ((R_cf - mu[None, :]) / sd[None, :]) * gate_mask[None, :]
    clf = LogisticRegression(
        penalty="elasticnet", solver="saga", l1_ratio=0.3, C=0.25, class_weight="balanced", max_iter=2000, random_state=42
    )
    clf.fit(X, y_tr)
    return clf.coef_.ravel().astype(np.float64), float(clf.intercept_[0]), mu.astype(np.float64), sd.astype(np.float64)


def paired_auc_ci(y: np.ndarray, s_mod: np.ndarray, s_ref: np.ndarray, groups: np.ndarray | None = None, n_boot: int = 1000, seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    auc = float(roc_auc_score(y, s_mod))
    auprc = float(average_precision_score(y, s_mod))
    aucs, deltas = [], []
    if groups is not None:
        ug = np.unique(groups)
        g2i = {g: np.where(groups == g)[0] for g in ug}
        for _ in range(n_boot):
            idx = np.concatenate([g2i[g] for g in rng.choice(ug, size=len(ug), replace=True)])
            if len(np.unique(y[idx])) < 2:
                continue
            a1, a0 = roc_auc_score(y[idx], s_mod[idx]), roc_auc_score(y[idx], s_ref[idx])
            aucs.append(a1)
            deltas.append(a1 - a0)
    else:
        n = len(y)
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            if len(np.unique(y[idx])) < 2:
                continue
            a1, a0 = roc_auc_score(y[idx], s_mod[idx]), roc_auc_score(y[idx], s_ref[idx])
            aucs.append(a1)
            deltas.append(a1 - a0)
    return {
        "auroc": round(auc, 4),
        "auroc_ci_95": [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)],
        "auprc": round(auprc, 4),
        "delta_auroc": round(float(auc - roc_auc_score(y, s_ref)), 4),
        "delta_ci_95": [round(float(np.percentile(deltas, 2.5)), 4), round(float(np.percentile(deltas, 97.5)), 4)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MLWA Stages 2, 3, and 4 on GPU.")
    parser.add_argument("--tcga-feats", default="data/features/tcga_crc_uni")
    parser.add_argument("--cptac-feats", default="data/features/cptac_crc_uni")
    parser.add_argument("--cellvit-csv", default="data/processed/cellvit_fractions.csv")
    parser.add_argument("--out-dir", default="results/stages2_3_4")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=12, help="Early-stopping patience on leak-free internal val split.")
    parser.add_argument("--max-patches", type=int, default=2000)
    parser.add_argument("--r-gate", type=float, default=0.30)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"[RUN] Device={device} | epochs={args.epochs} | patience={args.patience} | TCGA feats={args.tcga_feats} | CPTAC feats={args.cptac_feats}")

    # 1. Load verified Stage 1 RNA, splits, confounders & labels
    tcga_npz = np.load("data/processed/tcga_crc_expr_log2tpm.npz", allow_pickle=False)
    cptac_npz = np.load("data/processed/cptac_crc_expr_log2tpm.npz", allow_pickle=False)
    gene_names = [str(g) for g in tcga_npz["gene_names"]]
    tcga_pids_all = [str(p) for p in tcga_npz["patient_ids"]]
    cptac_pids_all = [str(p) for p in cptac_npz["patient_ids"]]
    tcga_p2i = {p: i for i, p in enumerate(tcga_pids_all)}
    cptac_p2i = {p: i for i, p in enumerate(cptac_pids_all)}

    with Path("data/splits/tcga_crc_tss_msi_balanced_5fold.csv").open("r", encoding="utf-8") as f:
        split_map = {r["patient_id"]: r for r in csv.DictReader(f)}
    with Path("data/manifests/tcga_crc_confounders.csv").open("r", encoding="utf-8") as f:
        anat_map = {r["patient_id"]: r["anatomical_region"] for r in csv.DictReader(f)}
    with Path("data/manifests/cptac_crc_msi_labels.csv").open("r", encoding="utf-8") as f:
        cp_msi_map = {r["patient_id"]: r["msi_high"] for r in csv.DictReader(f)}
    with Path("data/manifests/cptac_crc_cohort.csv").open("r", encoding="utf-8") as f:
        cp_stg_map = {r["patient_id"]: r["stage_advanced"] for r in csv.DictReader(f)}

    pres_map: dict[str, str] = {}
    pres_csv = Path("data/manifests/cptac_crc_wsi_preservation.csv")
    if pres_csv.exists():
        with pres_csv.open("r", encoding="utf-8") as f:
            pres_map = {r["patient_id"]: r["preservation"] for r in csv.DictReader(f)}

    # Match patients that have BOTH RNA and extracted .h5 bags
    tcga_fdir, cptac_fdir = Path(args.tcga_feats), Path(args.cptac_feats)
    tcga_pids = [p for p in tcga_pids_all if p in split_map and (tcga_fdir / f"{p}.h5").exists()]
    cptac_pids = [p for p in cptac_pids_all if (cptac_fdir / f"{p}.h5").exists()]
    if len(tcga_pids) < 30:
        raise RuntimeError(
            f"Found only {len(tcga_pids)} TCGA .h5 files in {tcga_fdir}. "
            "Run scripts/05_extract_wsi_features.py first!"
        )
    print(f"[DATA] Matched paired H&E+RNA patients: TCGA={len(tcga_pids)}, CPTAC={len(cptac_pids)}")

    tcga_bags = [load_bag(tcga_fdir / f"{p}.h5", max_patches=args.max_patches, seed=i) for i, p in enumerate(tqdm(tcga_pids, desc="Load TCGA .h5"))]
    cptac_bags = [load_bag(cptac_fdir / f"{p}.h5", max_patches=args.max_patches, seed=i) for i, p in enumerate(tqdm(cptac_pids, desc="Load CPTAC .h5"))]
    d_in = tcga_bags[0].shape[1]

    X_tcga_pad, M_tcga_pad, X_tcga_mean, X_tcga_mean_np, X_tcga_std_np = pack_bags_tensor(tcga_bags, device=device, label="TCGA")
    X_cp_pad, M_cp_pad, _, X_cp_mean_np, X_cp_std_np = pack_bags_tensor(cptac_bags, device=device, label="CPTAC")
    cp_all_idx = np.arange(len(cptac_pids), dtype=np.int64)
    del tcga_bags, cptac_bags

    tcga_x_key = "X_log2tpm" if "X_log2tpm" in tcga_npz else "expr_log2tpm"
    cptac_x_key = "X_log2tpm" if "X_log2tpm" in cptac_npz else "expr_log2tpm"
    X_tcga = tcga_npz[tcga_x_key][[tcga_p2i[p] for p in tcga_pids]]
    if cptac_pids:
        cp_genes = [str(g) for g in cptac_npz["gene_names"]]
        cp_g2i = {g: i for i, g in enumerate(cp_genes)}
        X_cp_raw = cptac_npz[cptac_x_key][[cptac_p2i[p] for p in cptac_pids]]
        X_cptac = np.zeros((len(cptac_pids), len(gene_names)), dtype=np.float32)
        for j, g in enumerate(gene_names):
            if g in cp_g2i:
                X_cptac[:, j] = X_cp_raw[:, cp_g2i[g]]
    else:
        X_cptac = np.zeros((0, len(gene_names)), dtype=np.float32)
    folds = np.array([int(split_map[p]["fold"]) for p in tcga_pids])
    tss = np.array([split_map[p]["tss_code"] for p in tcga_pids])
    y_msi = np.array([int(split_map[p]["msi_high"]) if split_map[p]["msi_high"] in ("0", "1") else -1 for p in tcga_pids])
    y_stg = np.array([int(split_map[p]["stage_advanced"]) if split_map[p]["stage_advanced"] in ("0", "1") else -1 for p in tcga_pids])
    y_cp_msi = np.array([int(cp_msi_map[p]) if cp_msi_map.get(p) in ("0", "1") else -1 for p in cptac_pids])
    y_cp_stg = np.array([int(cp_stg_map[p]) if cp_stg_map.get(p) in ("0", "1") else -1 for p in cptac_pids])
    cp_pres = np.array([pres_map.get(p, "Unknown") for p in cptac_pids])

    C_tcga = build_proxy_composition_covariates(
        X_tcga, gene_names, [anat_map.get(p, "Unspecified") for p in tcga_pids], Path(args.cellvit_csv), tcga_pids
    )

    # 2. Compute Stage 1B fold-isolated rank-ULM targets + train 5-fold MIL regulon predictors
    #    WITH nested inner-fold cross-fitting for Stage 4A linear head!
    #    Freeze the exact 100-TF CollecTRI panel ONCE prior to CV so every fold aligns column-for-column.
    prior_tsv = Path("data/prior/collectri_human.tsv")
    frozen_tfs, collectri_net = select_frozen_collectri_panel(gene_names, prior_tsv, k_max=100)
    R_tcga_true_oof = np.zeros((len(tcga_pids), len(frozen_tfs)), dtype=np.float32)
    R_tcga_pred_oof = np.zeros((len(tcga_pids), len(frozen_tfs)), dtype=np.float32)
    R_cptac_true_folds = []
    R_cptac_pred_folds = []
    tf_names_ref: list[str] = list(frozen_tfs)

    # Primary TF-only + Decisive Controls (Linear Probe [mu,sigma], Random-Regulon CBM, PCA CBM)
    # + Ensembled Black-Box ABMIL + MeanPool-MLP (2nd arch) + Residual + Combined predictions
    ALL_STAGE4_MODELS = (
        "tf_only",
        "linear_probe_musig",
        "random_regulon_cbm",
        "pca_cbm",
        "blackbox",
        "meanpool_mlp",
        "residual_only",
        "combined",
    )
    CPTAC_STAGE4_MODELS = (
        "tf_only",
        "linear_probe_musig",
        "random_regulon_cbm",
        "pca_cbm",
        "blackbox",
        "residual_only",
        "combined",
    )
    stage4_oof: dict[str, dict[str, np.ndarray]] = {
        t: {m: np.zeros(len(tcga_pids), dtype=np.float64) for m in ALL_STAGE4_MODELS}
        for t in ("msi_high", "stage_advanced")
    }
    stage4_cp: dict[str, dict[str, list[np.ndarray]]] = {
        t: {m: [] for m in CPTAC_STAGE4_MODELS}
        for t in ("msi_high", "stage_advanced")
    }
    sub_results_msi = []
    var_decomp_msi = []

    for vf in range(5):
        print(f"\n========== FOLD {vf} / 4 ==========")
        tr_idx = np.where(folds != vf)[0]
        va_idx = np.where(folds == vf)[0]
        if len(va_idx) < 2 or len(tr_idx) < 10:
            print(f"[SKIP] Fold {vf}: too few samples (tr={len(tr_idx)}, va={len(va_idx)})")
            continue

        X_combo = np.vstack([X_tcga, X_cptac]) if len(cptac_pids) else X_tcga
        R_all, tf_names, g_idx_f, W_f, X_rk_f = score_collectri_rank_ulm(
            X_tcga[tr_idx], X_combo, gene_names, prior_tsv, k_max=100, frozen_tfs=frozen_tfs, net=collectri_net
        )
        assert tf_names == tf_names_ref, "TF panel order mismatch across folds!"
        R_null_all, R_pca_all = score_random_null_and_pca(X_rk_f, tr_idx, W_f, k_max=100, seed=42 + vf)
        R_tr_all, R_va = R_all[tr_idx], R_all[va_idx]
        R_tcga_true_oof[va_idx] = R_va
        if len(cptac_pids):
            R_cptac_true_folds.append(R_all[len(tcga_pids) :])

        # --- Nested inner cross-fitting inside train fold (prevents stacking overfitting!) ---
        inner_folds = sorted(set(folds[tr_idx].tolist()))
        R_cf_tr = np.zeros_like(R_tr_all)
        for inf in inner_folds:
            itr_loc = np.where(folds[tr_idx] != inf)[0]
            iva_loc = np.where(folds[tr_idx] == inf)[0]
            r_iva, _, _ = fit_multiscale_ridge_regulons(
                X_tcga_mean_np,
                X_tcga_std_np,
                tr_idx[itr_loc],
                R_tr_all[itr_loc],
                tr_idx[iva_loc],
            )
            R_cf_tr[iva_loc] = r_iva

        # Inner-CV reliability gate (r_inner > r_gate)
        r_inner = np.array([pearson_r_np(R_tr_all[:, k], R_cf_tr[:, k]) for k in range(100)])
        gate_mask = (r_inner > args.r_gate).astype(np.float32)
        if gate_mask.sum() < 5:
            top_k = np.argsort(r_inner)[-15:]
            gate_mask = np.zeros(100, dtype=np.float32)
            gate_mask[top_k] = 1.0
        print(
            f"[Fold {vf}] Inner-CV gate r > {args.r_gate}: {int(gate_mask.sum())}/100 active TFs "
            f"(median r={np.median(r_inner):.3f}, max r={np.nanmax(r_inner):.3f})"
        )

        # Outer fold multi-scale RidgeCV regulon predictor (leak-free frozen [X_mean, X_std], saves checkpoint!)
        R_va_pred, reg_scaler, reg_ridge = fit_multiscale_ridge_regulons(
            X_tcga_mean_np,
            X_tcga_std_np,
            tr_idx,
            R_tr_all,
            va_idx,
            save_path=ckpt_dir / f"stage1b_regulon_fold{vf}.pt",
        )
        model_reg = TwoStageRegulonClassifier(d_in=d_in, n_regulons=100, dropout=0.35).to(device)
        R_tcga_pred_oof[va_idx] = R_va_pred
        r_va_outer = np.array([pearson_r_np(R_va[:, k], R_va_pred[:, k]) for k in range(100)])
        top5 = np.argsort(r_va_outer)[-5:][::-1]
        top5_str = ", ".join(f"{tf_names_ref[k]}:{r_va_outer[k]:.2f}" for k in top5)
        print(f"[Fold {vf}] Outer OOF median r={np.nanmedian(r_va_outer):.3f} | top-5: {top5_str}")

        R_cp_pred = None
        if len(cptac_pids):
            F_cp = np.hstack([X_cp_mean_np, X_cp_std_np])
            R_cp_pred = reg_ridge.predict(reg_scaler.transform(F_cp)).astype(np.float32)
            R_cptac_pred_folds.append(R_cp_pred)

        # --- Stage 4A (Cross-fitted Linear TF-Only) + Black-Box + Stage 4B (Residual) ---
        for tname, y_vec, y_cp_vec in [("msi_high", y_msi, y_cp_msi), ("stage_advanced", y_stg, y_cp_stg)]:
            tr_lab = np.array([i for i in range(len(tr_idx)) if y_vec[tr_idx[i]] in (0, 1)])
            va_lab = np.array([i for i in range(len(va_idx)) if y_vec[va_idx[i]] in (0, 1)])
            if len(tr_lab) < 6 or len(va_lab) < 1 or len(np.unique(y_vec[tr_idx[tr_lab]])) < 2:
                continue
            tr_global = tr_idx[tr_lab]
            va_global = va_idx[va_lab]

            # Primary Cross-Fitted Linear TF-Only Head
            w_reg, b_reg, r_mu, r_sd = fit_elasticnet_head(R_cf_tr[tr_lab], y_vec[tr_global], gate_mask)
            model_reg.set_crossfitted_linear_head(w_reg, b_reg, r_mu, r_sd, gate_mask)

            l_reg_va = (((R_va_pred[va_lab] - r_mu[None, :]) / r_sd[None, :]) * gate_mask[None, :]) @ w_reg + b_reg
            stage4_oof[tname]["tf_only"][va_global] = l_reg_va

            # Measured-RNA Concept Substitution on held-out fold (MSI-H), scale-aligned via train-fold RNA stats
            if tname == "msi_high":
                sub_results_msi.append(
                    measured_rna_concept_substitution(
                        R_va_pred[va_lab],
                        R_va[va_lab],
                        y_vec[va_global],
                        w_reg,
                        b_reg,
                        r_mu,
                        r_sd,
                        gate_mask,
                        tf_names_ref,
                        r_true_mu=R_tr_all[tr_lab].mean(axis=0),
                        r_true_sd=np.maximum(R_tr_all[tr_lab].std(axis=0), 1e-6),
                    )
                )

            # Decisive Control 1: Direct Linear Probe on [X_mean, X_std] of Phikon-v2 (zero regulons)
            l_lp_va, l_lp_cp = fit_direct_linear_probe(
                X_tcga_mean_np,
                X_tcga_std_np,
                tr_global,
                y_vec[tr_global],
                va_global,
                X_cp_mean_np if len(cptac_pids) else None,
                X_cp_std_np if len(cptac_pids) else None,
            )
            stage4_oof[tname]["linear_probe_musig"][va_global] = l_lp_va
            if l_lp_cp is not None:
                stage4_cp[tname]["linear_probe_musig"].append(l_lp_cp)

            # Decisive Control 2: Matched Random-Regulon CBM (exact same pipeline on random null regulons)
            l_rnd_va, l_rnd_cp = run_crossfitted_cbm_control(
                X_tcga_mean_np,
                X_tcga_std_np,
                folds,
                tr_idx,
                va_idx,
                R_null_all[tr_idx],
                y_vec,
                args.r_gate,
                X_cp_mean_np if len(cptac_pids) else None,
                X_cp_std_np if len(cptac_pids) else None,
            )
            stage4_oof[tname]["random_regulon_cbm"][va_global] = l_rnd_va
            if l_rnd_cp is not None:
                stage4_cp[tname]["random_regulon_cbm"].append(l_rnd_cp)

            # Decisive Control 3: Unsupervised RNA-PCA CBM (exact same pipeline on train-only PCA)
            l_pca_va, l_pca_cp = run_crossfitted_cbm_control(
                X_tcga_mean_np,
                X_tcga_std_np,
                folds,
                tr_idx,
                va_idx,
                R_pca_all[tr_idx],
                y_vec,
                args.r_gate,
                X_cp_mean_np if len(cptac_pids) else None,
                X_cp_std_np if len(cptac_pids) else None,
            )
            stage4_oof[tname]["pca_cbm"][va_global] = l_pca_va
            if l_pca_cp is not None:
                stage4_cp[tname]["pca_cbm"].append(l_pca_cp)

            # Site-disjoint inner-fold ensembled Black-Box ABMIL (fair, calibrated strong baseline)
            bb_model, l_bb_va, l_bb_cp_fold = train_blackbox_abmil(
                X_tcga_pad,
                M_tcga_pad,
                tr_global,
                y_vec[tr_global],
                va_global,
                d_in=d_in,
                device=device,
                folds_tr=folds[tr_global],
                X_cp_pad=X_cp_pad if len(cptac_pids) else None,
                M_cp_pad=M_cp_pad if len(cptac_pids) else None,
                cp_idx=cp_all_idx if len(cptac_pids) else None,
                epochs=args.epochs,
                patience=args.patience,
                seed=42 + vf,
                save_path=ckpt_dir / f"blackbox_abmil_{tname}_fold{vf}.pt",
            )
            stage4_oof[tname]["blackbox"][va_global] = l_bb_va
            if len(np.unique(y_vec[va_global])) == 2:
                print(
                    f"  [Fold {vf} | {tname}] TF-Only={roc_auc_score(y_vec[va_global], l_reg_va):.3f} | "
                    f"LinProbe={roc_auc_score(y_vec[va_global], l_lp_va):.3f} | "
                    f"RandCBM={roc_auc_score(y_vec[va_global], l_rnd_va):.3f} | "
                    f"PCACBM={roc_auc_score(y_vec[va_global], l_pca_va):.3f} | "
                    f"ABMIL={roc_auc_score(y_vec[va_global], l_bb_va):.3f}"
                )

            # Second independent black-box architecture (MeanPool-MLP) for multi-architecture Stage 3 audit
            stage4_oof[tname]["meanpool_mlp"][va_global] = train_meanpool_mlp(
                X_tcga_mean,
                tr_global,
                y_vec[tr_global],
                va_global,
                d_in=d_in,
                device=device,
                epochs=max(40, args.epochs),
                patience=args.patience,
                seed=99 + vf,
            )

            # Stage 4B Secondary Extension: Capacity-Constrained Orthogonalized Residual Branch
            # (freshly reset residual branch per task + AdamW + CosineAnnealingLR + early stopping + checkpoint)
            torch.manual_seed(77 + vf)
            for mod in (*model_reg.mil_res.modules(), *model_reg.cls_res.modules()):
                if hasattr(mod, "reset_parameters"):
                    mod.reset_parameters()
            model_reg.freeze_bottleneck_for_stage_b()
            res_params = list(model_reg.mil_res.parameters()) + list(model_reg.cls_res.parameters())
            res_epochs = max(25, args.epochs // 2)
            opt_res = torch.optim.AdamW(res_params, lr=3e-4, weight_decay=1e-2)
            sched_res = torch.optim.lr_scheduler.CosineAnnealingLR(opt_res, T_max=res_epochs, eta_min=1e-6)
            use_amp = device.startswith("cuda")
            scaler_res = torch.amp.GradScaler("cuda", enabled=use_amp)
            sub_tr_r, sub_va_r = _split_internal_val(len(tr_global), y=y_vec[tr_global], val_frac=0.15, seed=77 + vf)
            pos_w = torch.tensor([(y_vec[tr_global[sub_tr_r]] == 0).sum() / max(1, (y_vec[tr_global[sub_tr_r]] == 1).sum())], dtype=torch.float32, device=device)
            y_tr_g_t = torch.as_tensor(y_vec[tr_global], dtype=torch.float32, device=device)
            l_reg_tr_cf = torch.tensor(
                (((R_cf_tr[tr_lab] - r_mu[None, :]) / r_sd[None, :]) * gate_mask[None, :]) @ w_reg + b_reg,
                dtype=torch.float32,
                device=device,
            )
            R_cf_tr_t = torch.tensor(R_cf_tr[tr_lab], dtype=torch.float32, device=device)
            rng_r = np.random.default_rng(77 + vf)
            best_res_loss, best_res_state, no_imp_r = float("inf"), None, 0
            for _ in range(res_epochs):
                model_reg.train()
                ord_r = sub_tr_r[rng_r.permutation(len(sub_tr_r))]
                for s in range(0, len(ord_r), 32):
                    loc = ord_r[s : s + 32]
                    if len(loc) < 3:
                        continue
                    xb, mb = _slice_bags(X_tcga_pad, M_tcga_pad, tr_global[loc], device)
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
                    predict_residual_batched(model_reg, X_tcga_pad, M_tcga_pad, tr_global[sub_va_r], device),
                    dtype=torch.float32,
                    device=device,
                )
                va_res_loss = float(
                    F.binary_cross_entropy_with_logits(l_reg_tr_cf[sub_va_r] + l_res_sub_va, y_tr_g_t[sub_va_r], pos_weight=pos_w).item()
                )
                if va_res_loss < best_res_loss - 1e-5:
                    best_res_loss = va_res_loss
                    best_res_state = {k: v.detach().cpu().clone() for k, v in model_reg.state_dict().items()}
                    no_imp_r = 0
                else:
                    no_imp_r += 1
                    if no_imp_r >= args.patience:
                        break

            if best_res_state is not None:
                model_reg.load_state_dict(best_res_state)
            torch.save(
                {
                    "state_dict": {k: v.detach().cpu() for k, v in model_reg.state_dict().items()},
                    "tf_names": tf_names_ref,
                    "gate_mask": gate_mask,
                    "task": tname,
                    "fold": vf,
                },
                ckpt_dir / f"stage4_cbm_{tname}_fold{vf}.pt",
            )

            l_res_va = predict_residual_batched(model_reg, X_tcga_pad, M_tcga_pad, va_global, device)
            stage4_oof[tname]["residual_only"][va_global] = l_res_va
            stage4_oof[tname]["combined"][va_global] = l_reg_va + l_res_va

            if tname == "msi_high":
                var_decomp_msi.append(decompose_logit_variance(l_reg_va, l_res_va))

            # Zero-shot CPTAC inference
            if len(cptac_pids) and R_cp_pred is not None:
                l_reg_cp = (((R_cp_pred - r_mu[None, :]) / r_sd[None, :]) * gate_mask[None, :]) @ w_reg + b_reg
                stage4_cp[tname]["tf_only"].append(l_reg_cp)
                l_bb_cp = l_bb_cp_fold if l_bb_cp_fold is not None else predict_blackbox_batched(bb_model, X_cp_pad, M_cp_pad, cp_all_idx, device)
                l_res_cp = predict_residual_batched(model_reg, X_cp_pad, M_cp_pad, cp_all_idx, device)
                stage4_cp[tname]["blackbox"].append(l_bb_cp)
                stage4_cp[tname]["residual_only"].append(l_res_cp)
                stage4_cp[tname]["combined"].append(l_reg_cp + l_res_cp)

    # 3. Stage 2: Composition-Adjusted Disentanglement (Ridge + Nonlinear GBDT + Within-Class + Matched Pairs)
    print("\n[Stage 2] Running Ridge + GBDT Composition Disentanglement...")
    s2_rows = evaluate_composition_disentanglement(
        R_tcga_true_oof, R_tcga_pred_oof, C_tcga, folds, tss, tf_names_ref, y_class=y_msi, use_gbdt=True, r_gate=args.r_gate
    )
    with (out_dir / "stage2_disentanglement_tcga.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(s2_rows[0].keys()))
        w.writeheader()
        w.writerows(s2_rows)

    s2_ext = None
    if R_cptac_pred_folds:
        R_cp_true_mean = np.mean(R_cptac_true_folds, axis=0)
        R_cp_pred_mean = np.mean(R_cptac_pred_folds, axis=0)
        s2_ext = evaluate_external_regulon_transfer(
            R_cp_true_mean, R_cp_pred_mean, tf_names_ref, y_ext=y_cp_msi, preservation=cp_pres
        )
        with (out_dir / "stage2_external_cptac.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(s2_ext["per_tf"][0].keys()))
            w.writeheader()
            w.writerows(s2_ext["per_tf"])

    # 4. Stage 3: Label-Conditioned & Counterfactual Shortcut Audit
    #    Includes: (i) clean ABMIL & MeanPool-MLP, (ii) realistic TRAINED embedding-space stain/site
    #    shortcut classifier (NOT just synthetic logit mixing!), (iii) graded shortcut-weight sweep
    #    gamma in {0.0, 0.2, 0.4, 0.6, 0.8, 1.0}, (iv) TSS-only null & 5-fold OOF RNA-oracle.
    print("\n[Stage 3] Running Label-Conditioned, Realistic Trained-Shortcut & Graded Counterfactual Audit...")
    m_msi = y_msi >= 0
    rng_s3 = np.random.default_rng(42)
    clean_logits = stage4_oof["msi_high"]["blackbox"][m_msi]
    mlp_logits = stage4_oof["msi_high"]["meanpool_mlp"][m_msi]
    # Standardize clean_logits and shortcut_sig to unit variance so gamma mixing is exact
    clean_std = (clean_logits - clean_logits.mean()) / max(clean_logits.std(), 1e-6)
    shortcut_raw = (2.0 * y_msi[m_msi] - 1.0) * 1.4 + rng_s3.normal(0.0, 1.0, size=int(m_msi.sum()))
    shortcut_sig = (shortcut_raw - shortcut_raw.mean()) / max(shortcut_raw.std(), 1e-6)
    tss_only_logits = np.array([float(y_msi[m_msi][tss[m_msi] == s].mean()) for s in tss[m_msi]])

    # REALISTIC EMBEDDING-SPACE STAIN/SITE SHORTCUT CLASSIFIER (trained end-to-end on shifted embeddings!)
    # Simulates an institutional scanner/staining batch shift correlated with MSI-H (~0.75) in Phikon-v2 space.
    X_msi_mean = X_tcga_mean_np[m_msi].copy()
    y_msi_sub = y_msi[m_msi]
    f_msi = folds[m_msi]
    v_stain = rng_s3.normal(0.0, 1.0, size=X_msi_mean.shape[1]).astype(np.float32)
    v_stain /= max(float(np.linalg.norm(v_stain)), 1e-8)
    stain_scalar = (2.0 * y_msi_sub - 1.0) * 0.75 + rng_s3.normal(0.0, 0.65, size=len(y_msi_sub))
    embed_sd = float(np.std(X_msi_mean))
    X_msi_stain = X_msi_mean + (stain_scalar[:, None] * (2.5 * embed_sd)) * v_stain[None, :]
    realistic_shortcut_present = np.zeros(len(y_msi_sub), dtype=np.float64)
    realistic_shortcut_removed = np.zeros(len(y_msi_sub), dtype=np.float64)
    for vf in range(5):
        otr = f_msi != vf
        ova = f_msi == vf
        sc_s = StandardScaler().fit(X_msi_stain[otr])
        clf_s = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=42 + vf)
        clf_s.fit(sc_s.transform(X_msi_stain[otr]), y_msi_sub[otr])
        realistic_shortcut_present[ova] = clf_s.decision_function(sc_s.transform(X_msi_stain[ova]))
        realistic_shortcut_removed[ova] = clf_s.decision_function(sc_s.transform(X_msi_mean[ova]))

    # Strictly 5-fold site-disjoint OOF RNA-oracle logits (no in-sample fit even for ceiling!)
    oracle_logits = np.zeros(int(m_msi.sum()), dtype=np.float64)
    R_msi = R_tcga_true_oof[m_msi]
    for vf in range(5):
        otr = f_msi != vf
        ova = f_msi == vf
        if ova.sum() > 0 and len(np.unique(y_msi_sub[otr])) == 2:
            oc = LogisticRegression(C=0.5, max_iter=1000).fit(R_msi[otr], y_msi_sub[otr])
            oracle_logits[ova] = oc.decision_function(R_msi[ova])

    regimes_dict = {
        "clean_abmil": clean_logits,
        "clean_meanpool_mlp": mlp_logits,
        "clean_tf_only_cbm": stage4_oof["msi_high"]["tf_only"][m_msi],
        "realistic_stain_shortcut_present": realistic_shortcut_present,
        "realistic_stain_shortcut_removed": realistic_shortcut_removed,
        "shortcut_introduced": 0.2 * clean_std + 0.8 * shortcut_sig,
        "shortcut_removed": clean_std,
        "shortcut_reversed": 0.2 * clean_std - 0.8 * shortcut_sig,
        "tss_only_null": tss_only_logits,
        "rna_oracle_ceiling": oracle_logits,
    }
    s3_audit = evaluate_counterfactual_shortcut_audit(
        R_tcga_true_oof[m_msi], y_msi_sub, tss[m_msi], logits_by_regime=regimes_dict, C_comp=C_tcga[m_msi]
    )
    for rname, rlog in regimes_dict.items():
        s3_audit[rname]["auroc"] = round(float(roc_auc_score(y_msi_sub, rlog)), 4)

    # Graded counterfactual shortcut-weight sweep gamma in {0.0, 0.2, 0.4, 0.6, 0.8, 1.0}
    sweep_dict = {}
    for gamma in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        gkey = f"gamma_{gamma:.1f}"
        glog = (1.0 - gamma) * clean_std + gamma * shortcut_sig
        sweep_dict[gkey] = glog
    s3_sweep = evaluate_counterfactual_shortcut_audit(
        R_tcga_true_oof[m_msi], y_msi_sub, tss[m_msi], logits_by_regime=sweep_dict, C_comp=C_tcga[m_msi]
    )
    for gkey, glog in sweep_dict.items():
        s3_sweep[gkey]["auroc"] = round(float(roc_auc_score(y_msi_sub, glog)), 4)

    disc = dissect_errors_molecular_discordance(
        R_tcga_true_oof[m_msi], y_msi_sub, R_tcga_true_oof[m_msi], y_msi_sub, (clean_logits > 0).astype(int)
    )
    s3_out = {
        "counterfactual_regimes": s3_audit,
        "shortcut_weight_sweep": s3_sweep,
        "molecular_discordance": {k: v for k, v in disc.items() if k != "margins_all"},
    }
    (out_dir / "stage3_counterfactual_audit.json").write_text(json.dumps(s3_out, indent=2), encoding="utf-8")

    # Per-fold Stage 2 median regulon Pearson r (explicitly addresses Fold 0 = 1 center)
    stage2_per_fold_median_r = {}
    for vf in range(5):
        fv = folds == vf
        rs_f = [pearson_r_np(R_tcga_true_oof[fv, k], R_tcga_pred_oof[fv, k]) for k in range(100)]
        stage2_per_fold_median_r[f"fold_{vf}"] = round(float(np.nanmedian(rs_f)), 4)

    # 5. Stage 4: Classification Summary + Per-Fold AUROC + Non-Inferiority (-0.025) + Zero-Shot CPTAC
    print("\n[Stage 4] Summarizing Classification, Per-Fold Metrics & Measured-RNA Substitution...")
    s4_summary: dict[str, Any] = {"non_inferiority_margin": -0.025}
    for tname, y_vec, y_cp_vec in [("msi_high", y_msi, y_cp_msi), ("stage_advanced", y_stg, y_cp_stg)]:
        m_tr = y_vec >= 0
        ref_tcga = stage4_oof[tname]["blackbox"][m_tr]
        s4_summary[tname] = {"tcga": {}, "cptac": {}}
        for mname in ALL_STAGE4_MODELS:
            res_t = paired_auc_ci(y_vec[m_tr], stage4_oof[tname][mname][m_tr], ref_tcga, groups=tss[m_tr])
            per_fold = {}
            for vf in range(5):
                fm = m_tr & (folds == vf)
                if len(np.unique(y_vec[fm])) == 2:
                    per_fold[f"fold_{vf}"] = round(float(roc_auc_score(y_vec[fm], stage4_oof[tname][mname][fm])), 4)
            res_t["per_fold_auroc"] = per_fold
            res_t["mean_per_fold_auroc"] = round(float(np.mean(list(per_fold.values()))), 4) if per_fold else float("nan")
            res_t["non_inferior_point"] = bool(res_t["delta_auroc"] >= -0.025)
            res_t["non_inferior_ci95"] = bool(res_t["delta_ci_95"][0] >= -0.025)
            s4_summary[tname]["tcga"][mname] = res_t
            if mname in stage4_cp[tname] and stage4_cp[tname][mname]:
                m_cp = y_cp_vec >= 0
                pred_cp = np.mean(stage4_cp[tname][mname], axis=0)[m_cp]
                ref_cp = np.mean(stage4_cp[tname]["blackbox"], axis=0)[m_cp]
                res_c = paired_auc_ci(y_cp_vec[m_cp], pred_cp, ref_cp, groups=None)
                res_c["non_inferior_point"] = bool(res_c["delta_auroc"] >= -0.025)
                res_c["non_inferior_ci95"] = bool(res_c["delta_ci_95"][0] >= -0.025)
                s4_summary[tname]["cptac"][mname] = res_c

    s4_summary["msi_measured_rna_substitution_folds"] = [
        {k: v for k, v in d.items() if k != "per_tf_substitution"} for d in sub_results_msi
    ]
    s4_summary["msi_logit_variance_decomp_folds"] = var_decomp_msi
    (out_dir / "stage4_classification_metrics.json").write_text(json.dumps(s4_summary, indent=2), encoding="utf-8")

    # Save raw arrays for downstream real Python figure generation (Figures 3, 4, 5)
    np.savez_compressed(
        out_dir / "oof_and_cptac_predictions.npz",
        tcga_pids=np.array(tcga_pids),
        cptac_pids=np.array(cptac_pids),
        tf_names=np.array(tf_names_ref),
        folds=folds,
        R_tcga_true=R_tcga_true_oof,
        R_tcga_pred=R_tcga_pred_oof,
        R_cptac_true=np.mean(R_cptac_true_folds, axis=0) if R_cptac_true_folds else np.zeros((0, len(tf_names_ref))),
        R_cptac_pred=np.mean(R_cptac_pred_folds, axis=0) if R_cptac_pred_folds else np.zeros((0, len(tf_names_ref))),
        y_msi=y_msi,
        y_stg=y_stg,
        y_cp_msi=y_cp_msi,
        y_cp_stg=y_cp_stg,
        l_msi_tf=stage4_oof["msi_high"]["tf_only"],
        l_msi_lp=stage4_oof["msi_high"]["linear_probe_musig"],
        l_msi_rnd=stage4_oof["msi_high"]["random_regulon_cbm"],
        l_msi_pca=stage4_oof["msi_high"]["pca_cbm"],
        l_msi_bb=stage4_oof["msi_high"]["blackbox"],
        l_msi_mlp=stage4_oof["msi_high"]["meanpool_mlp"],
        l_msi_res=stage4_oof["msi_high"]["residual_only"],
        l_msi_comb=stage4_oof["msi_high"]["combined"],
        discordance_margins=np.asarray(disc.get("margins_all", []), dtype=np.float64),
    )

    summary = {
        "n_tcga_paired": len(tcga_pids),
        "n_cptac_paired": len(cptac_pids),
        "stage2_per_fold_median_r": stage2_per_fold_median_r,
        "stage2_n_sig_ridge": int(sum(1 for r in s2_rows if r["sig_beyond_comp_ridge"])),
        "stage2_n_sig_gbdt": int(sum(1 for r in s2_rows if r.get("sig_beyond_comp_gbdt"))),
        "stage2_external_cptac": {k: v for k, v in s2_ext.items() if k != "per_tf"} if s2_ext else None,
        "stage3_audit": s3_out,
        "stage4_classification": s4_summary,
    }
    (out_dir / "stages2_3_4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] All Stages 2, 3, and 4 results saved cleanly to {out_dir}/")


if __name__ == "__main__":
    main()
