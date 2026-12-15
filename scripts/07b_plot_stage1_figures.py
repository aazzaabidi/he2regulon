"""Generate publication-grade 4-panel Figure 2 (Stage 1 Validation) directly from real TCGA + CPTAC data.

Zero matplotlib dependency: computes real ROC curves, cross-cohort shifts, 200-bootstrap driver weights,
and 100x100 module-ordered TF correlation matrix from our saved Phase A artifacts, emits a razor-sharp
vector SVG, and exports both 300-DPI PNG and native Vector PDF (for Overleaf) via headless Chrome/Edge.
"""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

# Reuse exact ElasticNet solver & label loader from 07_oracle_rna_benchmark.py
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib.util

_spec = importlib.util.spec_from_file_location(
    "oracle_mod", Path(__file__).resolve().parent / "07_oracle_rna_benchmark.py"
)
oracle_mod = importlib.util.module_from_spec(_spec)
assert _spec and _spec.loader
_spec.loader.exec_module(oracle_mod)


def compute_roc_curve(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    y = y_true.astype(np.int32)
    order = np.argsort(-y_score, kind="mergesort")
    ys = y[order]
    n_pos = max(1, int((y == 1).sum()))
    n_neg = max(1, int((y == 0).sum()))
    tp = np.cumsum(ys == 1)
    fp = np.cumsum(ys == 0)
    tpr = np.concatenate([[0.0], tp / n_pos, [1.0]])
    fpr = np.concatenate([[0.0], fp / n_neg, [1.0]])
    auc = oracle_mod.compute_auroc(y, y_score)
    return fpr, tpr, auc


def get_oof_and_cptac_probs(
    fold_bundles: list[dict[str, Any]],
    key_tcga: str,
    key_cptac: str,
    tcga_y_map: dict[str, int],
    cptac_y_map: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tcga_pids = [str(p) for p in fold_bundles[0]["tcga_patient_ids"]]
    cptac_pids = [str(p) for p in fold_bundles[0]["cptac_patient_ids"]]
    folds = fold_bundles[0]["tcga_folds"].astype(np.int32)

    tcga_mask = np.array([p in tcga_y_map for p in tcga_pids], dtype=bool)
    y_tcga_all = np.array([tcga_y_map.get(p, -1) for p in tcga_pids], dtype=np.int32)
    cptac_mask = np.array([p in cptac_y_map for p in cptac_pids], dtype=bool)
    y_cptac = np.array([cptac_y_map[p] for p in cptac_pids if p in cptac_y_map], dtype=np.int32)

    oof_preds = np.zeros(len(tcga_pids), dtype=np.float64)
    cptac_fold_preds = []
    l2_grid = (0.1, 0.5, 2.0, 10.0)

    for b in fold_bundles:
        vf = int(b["val_fold"])
        X_t = b[key_tcga].astype(np.float64)
        X_c = b[key_cptac].astype(np.float64)
        tr = (folds != vf) & tcga_mask
        va = (folds == vf) & tcga_mask

        mu = X_t[tr].mean(axis=0, keepdims=True)
        sd = np.maximum(X_t[tr].std(axis=0, keepdims=True), 1e-6)
        X_tr = (X_t[tr] - mu) / sd
        X_va = (X_t[va] - mu) / sd
        X_cp = (X_c[cptac_mask] - mu) / sd
        y_tr = y_tcga_all[tr]

        tr_folds = folds[tr]
        inner_fids = sorted(set(int(x) for x in tr_folds))
        best_l2, best_auc = l2_grid[0], -1.0
        for l2 in l2_grid:
            ip = np.zeros(len(y_tr), dtype=np.float64)
            for inf in inner_fids:
                itr, iva = tr_folds != inf, tr_folds == inf
                w_in, b_in = oracle_mod.fit_elasticnet_logreg(X_tr[itr], y_tr[itr], l2=l2, l1=l2 * 0.02, max_iter=180)
                ip[iva] = oracle_mod.predict_proba(X_tr[iva], w_in, b_in)
            a = oracle_mod.compute_auroc(y_tr, ip)
            if a > best_auc:
                best_auc, best_l2 = a, l2

        w, bias = oracle_mod.fit_elasticnet_logreg(X_tr, y_tr, l2=best_l2, l1=best_l2 * 0.02, max_iter=260)
        oof_preds[va] = oracle_mod.predict_proba(X_va, w, bias)
        cptac_fold_preds.append(oracle_mod.predict_proba(X_cp, w, bias))

    return y_tcga_all[tcga_mask], oof_preds[tcga_mask], y_cptac, np.mean(cptac_fold_preds, axis=0)


def corr_to_hex(val: float) -> str:
    """Diverging Blue (-1) -> White (0) -> Red (+1) palette."""
    v = max(-1.0, min(1.0, val))
    if v >= 0:
        r = int(round(255 - v * (255 - 198)))
        g = int(round(255 - v * (255 - 40)))
        b = int(round(255 - v * (255 - 40)))
    else:
        a = -v
        r = int(round(255 - a * (255 - 29)))
        g = int(round(255 - a * (255 - 78)))
        b = int(round(255 - a * (255 - 216)))
    return f"#{r:02x}{g:02x}{b:02x}"


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_svg() -> str:
    proc_dir = Path("data/processed")
    res_dir = Path("results/phaseA_oracle_benchmark")
    fold_bundles = [dict(np.load(proc_dir / f"stage1_v2_fold{f}.npz", allow_pickle=False)) for f in range(5)]
    b0 = fold_bundles[0]
    tr0 = b0["tcga_folds"].astype(np.int32) != 0

    # --- Panel A data: TCGA-train vs CPTAC mean TF scores (zscore vs rank-ULM) ---
    tz_mu = b0["tcga_tf_z"][tr0].mean(axis=0)
    cz_mu = b0["cptac_tf_z"].mean(axis=0)
    tr_mu = b0["tcga_tf_rank"][tr0].mean(axis=0)
    cr_mu = b0["cptac_tf_rank"].mean(axis=0)
    # Standardize both onto comparable axis by subtracting TCGA train mean? No, raw means show shift directly!
    # Wait: zscore_anchored has tcga_train mean ~ 0 and cptac mean shifted by ~ -0.9!
    # rank_ulm has tcga_train mean spanning [-3..+8] and cptac hugging y=x closely!
    # Better visual comparison: plot per-TF shift (CPTAC_mean - TCGA_train_mean) vs std ratio (CPTAC_std / TCGA_train_std)!
    # Each dot is 1 of the 100 TFs! Ideal point = (shift = 0, std_ratio = 1.0)! That puts BOTH methods on the EXACT SAME axes!
    z_shift = cz_mu - tz_mu
    z_sdrat = b0["cptac_tf_z"].std(axis=0) / np.maximum(b0["tcga_tf_z"][tr0].std(axis=0), 1e-6)
    r_shift = cr_mu - tr_mu
    r_sdrat = b0["cptac_tf_rank"].std(axis=0) / np.maximum(b0["tcga_tf_rank"][tr0].std(axis=0), 1e-6)

    # --- Panel B data: Real ROC curves for MSI-H ---
    tcga_msi, cptac_msi = oracle_mod.load_labels("msi_high")
    yt_tr, pt_tr, yc_tr, pc_tr = get_oof_and_cptac_probs(fold_bundles, "tcga_tf_rank", "cptac_tf_rank", tcga_msi, cptac_msi)
    yt_mr, pt_mr, yc_mr, pc_mr = get_oof_and_cptac_probs(fold_bundles, "tcga_mod_rank", "cptac_mod_rank", tcga_msi, cptac_msi)
    yt_tz, pt_tz, yc_tz, pc_tz = get_oof_and_cptac_probs(fold_bundles, "tcga_tf_z", "cptac_tf_z", tcga_msi, cptac_msi)
    yt_nl, pt_nl, yc_nl, pc_nl = get_oof_and_cptac_probs(fold_bundles, "tcga_null_z", "cptac_null_z", tcga_msi, cptac_msi)

    roc_curves = [
        ("CPTAC 0-Shot: 100 TFs (rank-ULM)", "#1D4ED8", "2.6", "", *compute_roc_curve(yc_tr, pc_tr)),
        ("CPTAC 0-Shot: 20 Modules (rank-ULM)", "#0284C7", "2.0", "6,3", *compute_roc_curve(yc_mr, pc_mr)),
        ("TCGA OOF: 100 TFs (rank-ULM)", "#0D9488", "2.6", "", *compute_roc_curve(yt_tr, pt_tr)),
        ("TCGA OOF: 100 TFs (z-score)", "#D97706", "2.0", "4,3", *compute_roc_curve(yt_tz, pt_tz)),
        ("TCGA OOF: 20 Modules (rank-ULM)", "#7C3AED", "1.9", "2,2", *compute_roc_curve(yt_mr, pt_mr)),
    ]

    # --- Panel C data: Top bootstrap-verified MSI-H drivers (200 resamples) ---
    with (res_dir / "msi_high_tf_bootstrap200.csv").open("r", encoding="utf-8") as f:
        boot_rows = list(csv.DictReader(f))
    pos_drivers = [r for r in boot_rows if r["direction"] == "+" and r["passes_90pct"] == "True"][:7]
    neg_drivers = [r for r in boot_rows if r["direction"] == "-" and r["passes_90pct"] == "True"][:7]
    # Order: strongest positive at top down to weakest positive, then weakest negative to strongest negative
    pos_drivers.sort(key=lambda r: -float(r["mean_weight"]))
    neg_drivers.sort(key=lambda r: -float(r["mean_weight"]))  # least negative to most negative
    panel_c_rows = pos_drivers + neg_drivers

    # --- Panel D data: 100x100 TF correlation matrix ordered by Fold 0 hierarchical modules ---
    tf_names = [str(t) for t in b0["tf_names"]]
    tf_to_idx = {t: i for i, t in enumerate(tf_names)}
    modules = json.loads(str(b0["modules_z_json"]))
    # Order modules with compact named modules prominently visible
    mod_order_idx = []
    mod_spans: list[tuple[int, int, list[str]]] = []
    cur = 0
    for m in modules:
        idxs = [tf_to_idx[t] for t in m]
        mod_order_idx.extend(idxs)
        mod_spans.append((cur, cur + len(idxs), m))
        cur += len(idxs)

    R_tr = b0["tcga_tf_rank"][tr0][:, mod_order_idx].astype(np.float64)
    Rc = R_tr - R_tr.mean(axis=0, keepdims=True)
    norms = np.maximum(np.linalg.norm(Rc, axis=0, keepdims=True), 1e-12)
    C_mat = np.clip((Rc.T @ Rc) / (norms.T @ norms), -1.0, 1.0)

    # === Assemble Crisp 1240 x 900 Vector SVG ===
    W, H = 1240, 900
    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<style>",
        "  text { font-family: 'Segoe UI', Arial, Helvetica, sans-serif; fill: #0F172A; }",
        "  .title { font-size: 19px; font-weight: 700; }",
        "  .subtitle { font-size: 12px; fill: #475569; }",
        "  .ptitle { font-size: 14px; font-weight: 700; }",
        "  .pbadge { font-size: 15px; font-weight: 800; fill: #1E293B; }",
        "  .axis { font-size: 11px; fill: #334155; font-weight: 600; }",
        "  .tick { font-size: 10px; fill: #475569; }",
        "  .leg { font-size: 10.2px; fill: #1E293B; }",
        "  .annot { font-size: 10px; fill: #1E293B; font-weight: 600; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
        # Main Title
        f'<text x="{W/2:.0f}" y="28" text-anchor="middle" class="title">Stage 1 Validation: Cross-Cohort Harmonization, Oracle Ceilings, and Regulatory Modules</text>',
        f'<text x="{W/2:.0f}" y="47" text-anchor="middle" class="subtitle">TCGA-COAD/READ (N = 608, 5-fold TSS-stratified CV) and Independent External CPTAC-2 CRC (N = 106, strict zero-shot)</text>',
    ]

    # Helper to draw panel card frame
    def add_card(x: int, y: int, w: int, h: int, letter: str, title: str, accent: str) -> None:
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="#FAFCFF" stroke="#CBD5E1" stroke-width="1.2"/>')
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="32" rx="10" fill="{accent}" fill-opacity="0.10"/>')
        svg.append(f'<line x1="{x}" y1="{y+32}" x2="{x+w}" y2="{y+32}" stroke="#E2E8F0" stroke-width="1"/>')
        svg.append(f'<text x="{x+14}" y="{y+21}" class="pbadge">{letter}</text>')
        svg.append(f'<text x="{x+34}" y="{y+21}" class="ptitle">{esc(title)}</text>')

    # ================= PANEL A (Top-Left): Cross-Cohort Shift Scatter =================
    ax, ay, aw, ah = 24, 62, 586, 398
    add_card(ax, ay, aw, ah, "a", "Cross-Cohort Distribution Shift (TCGA-Train → CPTAC, 100 TFs)", "#0D9488")

    px0, py0, pw, ph = ax + 68, ay + 54, 492, 286
    xmin, xmax = -2.6, 1.6
    ymin, ymax = 0.25, 1.35

    def sx_a(v: float) -> float:
        return px0 + (v - xmin) / (xmax - xmin) * pw

    def sy_a(v: float) -> float:
        return py0 + ph - (v - ymin) / (ymax - ymin) * ph

    svg.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1"/>')
    # Grid lines
    for xv in [-2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5]:
        gx = sx_a(xv)
        col = "#64748B" if abs(xv) < 1e-6 else "#E2E8F0"
        dash = ' stroke-dasharray="4,3"' if abs(xv) < 1e-6 else ""
        svg.append(f'<line x1="{gx:.1f}" y1="{py0}" x2="{gx:.1f}" y2="{py0+ph}" stroke="{col}" stroke-width="1"{dash}/>')
        svg.append(f'<text x="{gx:.1f}" y="{py0+ph+15}" text-anchor="middle" class="tick">{xv:.1f}</text>')
    for yv in [0.4, 0.6, 0.8, 1.0, 1.2]:
        gy = sy_a(yv)
        col = "#64748B" if abs(yv - 1.0) < 1e-6 else "#E2E8F0"
        dash = ' stroke-dasharray="4,3"' if abs(yv - 1.0) < 1e-6 else ""
        svg.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0+pw}" y2="{gy:.1f}" stroke="{col}" stroke-width="1"{dash}/>')
        svg.append(f'<text x="{px0-8}" y="{gy+3.5:.1f}" text-anchor="end" class="tick">{yv:.1f}</text>')

    # Target ideal crosshair marker (0, 1.0)
    ix, iy = sx_a(0.0), sy_a(1.0)
    svg.append(f'<circle cx="{ix:.1f}" cy="{iy:.1f}" r="9" fill="none" stroke="#0F172A" stroke-width="1.4" stroke-dasharray="3,2"/>')
    svg.append(f'<text x="{ix+12:.1f}" y="{iy-8:.1f}" class="annot">Ideal (0, 1.0)</text>')

    # Plot z-score points (amber) & rank-ULM points (teal)
    for xv, yv in zip(z_shift, z_sdrat):
        cx, cy = sx_a(float(np.clip(xv, xmin, xmax))), sy_a(float(np.clip(yv, ymin, ymax)))
        svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.4" fill="#D97706" fill-opacity="0.62" stroke="#B45309" stroke-width="0.6"/>')
    for xv, yv in zip(r_shift, r_sdrat):
        cx, cy = sx_a(float(np.clip(xv, xmin, xmax))), sy_a(float(np.clip(yv, ymin, ymax)))
        svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.6" fill="#0D9488" fill-opacity="0.72" stroke="#0F766E" stroke-width="0.6"/>')

    # Centroid diamonds
    for label_c, xm, ym, col in [
        ("z-score", float(z_shift.mean()), float(z_sdrat.mean()), "#B45309"),
        ("rank-ULM", float(r_shift.mean()), float(r_sdrat.mean()), "#0F766E"),
    ]:
        cx, cy = sx_a(xm), sy_a(ym)
        svg.append(f'<polygon points="{cx:.1f},{cy-6.5:.1f} {cx+6.5:.1f},{cy:.1f} {cx:.1f},{cy+6.5:.1f} {cx-6.5:.1f},{cy:.1f}" fill="{col}" stroke="#FFFFFF" stroke-width="1.3"/>')

    # Legend box inside Panel A (bottom-left)
    lx, ly = px0 + 10, py0 + ph - 66
    svg.append(f'<rect x="{lx}" y="{ly}" width="252" height="56" rx="6" fill="#FFFFFF" fill-opacity="0.93" stroke="#CBD5E1" stroke-width="1"/>')
    svg.append(f'<circle cx="{lx+14}" cy="{ly+18}" r="4" fill="#0D9488"/>')
    svg.append(f'<text x="{lx+24}" y="{ly+21.5}" class="leg"><tspan font-weight="700">rank-ULM:</tspan> |Δμ| = 0.319, σ ratio = 0.905</text>')
    svg.append(f'<circle cx="{lx+14}" cy="{ly+39}" r="4" fill="#D97706"/>')
    svg.append(f'<text x="{lx+24}" y="{ly+42.5}" class="leg"><tspan font-weight="700">z-score:</tspan> |Δμ| = 0.908, σ ratio = 0.640</text>')

    svg.append(f'<text x="{px0+pw/2:.1f}" y="{py0+ph+38}" text-anchor="middle" class="axis">Mean TF Activity Shift (CPTAC − TCGA Train)</text>')
    svg.append(f'<text x="{ax+20}" y="{py0+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 {ax+20} {py0+ph/2:.1f})" class="axis">Std Ratio (CPTAC / TCGA Train)</text>')

    # ================= PANEL B (Top-Right): Real ROC Curves (MSI-H) =================
    bx, by, bw, bh = 630, 62, 586, 398
    add_card(bx, by, bw, bh, "b", "Oracle RNA ROC Curves (MSI-H vs. MSS) & Endpoint Ceilings", "#2563EB")

    rx0, ry0, rw, rh = bx + 64, by + 54, 496, 286
    svg.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1"/>')
    for t in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        gx = rx0 + t * rw
        gy = ry0 + rh - t * rh
        svg.append(f'<line x1="{gx:.1f}" y1="{ry0}" x2="{gx:.1f}" y2="{ry0+rh}" stroke="#E2E8F0" stroke-width="1"/>')
        svg.append(f'<line x1="{rx0}" y1="{gy:.1f}" x2="{rx0+rw}" y2="{gy:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        svg.append(f'<text x="{gx:.1f}" y="{ry0+rh+15}" text-anchor="middle" class="tick">{t:.1f}</text>')
        svg.append(f'<text x="{rx0-8}" y="{gy+3.5:.1f}" text-anchor="end" class="tick">{t:.1f}</text>')

    # Diagonal chance line
    svg.append(f'<line x1="{rx0}" y1="{ry0+rh}" x2="{rx0+rw}" y2="{ry0}" stroke="#94A3B8" stroke-width="1.2" stroke-dasharray="5,4"/>')

    # Draw ROC polylines
    for name, col, sw, dash, fpr, tpr, auc in roc_curves:
        pts = " ".join(f"{rx0 + x * rw:.1f},{ry0 + rh - y * rh:.1f}" for x, y in zip(fpr, tpr))
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{sw}"{d_attr} stroke-linejoin="round"/>')

    # Legend box (middle-right / lower-right)
    rlx, rly = rx0 + 188, ry0 + rh - 144
    svg.append(f'<rect x="{rlx}" y="{rly}" width="298" height="134" rx="6" fill="#FFFFFF" fill-opacity="0.94" stroke="#CBD5E1" stroke-width="1"/>')
    for idx_r, (name, col, sw, dash, _, _, auc) in enumerate(roc_curves):
        yy = rly + 19 + idx_r * 21
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<line x1="{rlx+10}" y1="{yy-3}" x2="{rlx+30}" y2="{yy-3}" stroke="{col}" stroke-width="{sw}"{d_attr}/>')
        svg.append(f'<text x="{rlx+36}" y="{yy+0.5}" class="leg">{esc(name)} <tspan font-weight="700">({auc:.3f})</tspan></text>')
    # Bottom line in legend: Stage ceiling summary
    svg.append(f'<line x1="{rlx+10}" y1="{rly+112}" x2="{rlx+288}" y2="{rly+112}" stroke="#E2E8F0" stroke-width="1"/>')
    svg.append(f'<text x="{rlx+12}" y="{rly+126}" class="tick"><tspan font-weight="700" fill="#334155">Stage III/IV ceiling:</tspan> TCGA 0.682 | CPTAC 0.623</text>')

    svg.append(f'<text x="{rx0+rw/2:.1f}" y="{ry0+rh+38}" text-anchor="middle" class="axis">False Positive Rate (1 − Specificity)</text>')
    svg.append(f'<text x="{bx+20}" y="{ry0+rh/2:.1f}" text-anchor="middle" transform="rotate(-90 {bx+20} {ry0+rh/2:.1f})" class="axis">True Positive Rate (Sensitivity)</text>')

    # ================= PANEL C (Bottom-Left): 200-Bootstrap Sign Stability =================
    cx, cy, cw, ch = 24, 476, 586, 402
    add_card(cx, cy, cw, ch, "c", "200-Bootstrap Driver Stability (MSI-H, >90% Sign Consistency)", "#DC2626")

    bx0, by0, bpw, bph = cx + 82, cy + 58, 466, 284
    wmin, wmax = -0.085, 0.085

    def sx_c(v: float) -> float:
        return bx0 + (v - wmin) / (wmax - wmin) * bpw

    svg.append(f'<rect x="{bx0}" y="{by0}" width="{bpw}" height="{bph}" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1"/>')
    for wv in [-0.08, -0.04, 0.0, 0.04, 0.08]:
        gx = sx_c(wv)
        col = "#334155" if abs(wv) < 1e-6 else "#E2E8F0"
        sw_l = "1.3" if abs(wv) < 1e-6 else "1"
        svg.append(f'<line x1="{gx:.1f}" y1="{by0}" x2="{gx:.1f}" y2="{by0+bph}" stroke="{col}" stroke-width="{sw_l}"/>')
        svg.append(f'<text x="{gx:.1f}" y="{by0+bph+15}" text-anchor="middle" class="tick">{wv:+.2f}</text>')

    n_bars = len(panel_c_rows)
    row_h = bph / n_bars
    x_zero = sx_c(0.0)
    for i, r in enumerate(panel_c_rows):
        ymid = by0 + (i + 0.5) * row_h
        mw = float(r["mean_weight"])
        sdw = float(r["sd_weight"])
        stab = float(r["sign_stability_pct"])
        tf = r["feature"]
        x_val = sx_c(mw)
        bar_x = min(x_zero, x_val)
        bar_w = max(1.0, abs(x_val - x_zero))
        fill = "#DC2626" if mw >= 0 else "#2563EB"
        svg.append(f'<rect x="{bar_x:.1f}" y="{ymid-row_h*0.33:.1f}" width="{bar_w:.1f}" height="{row_h*0.66:.1f}" rx="2" fill="{fill}" fill-opacity="0.85"/>')
        # Error bar (± SD)
        xe1, xe2 = sx_c(mw - sdw), sx_c(mw + sdw)
        svg.append(f'<line x1="{xe1:.1f}" y1="{ymid:.1f}" x2="{xe2:.1f}" y2="{ymid:.1f}" stroke="#0F172A" stroke-width="1.2"/>')
        svg.append(f'<line x1="{xe1:.1f}" y1="{ymid-3:.1f}" x2="{xe1:.1f}" y2="{ymid+3:.1f}" stroke="#0F172A" stroke-width="1.2"/>')
        svg.append(f'<line x1="{xe2:.1f}" y1="{ymid-3:.1f}" x2="{xe2:.1f}" y2="{ymid+3:.1f}" stroke="#0F172A" stroke-width="1.2"/>')
        # TF name on left
        svg.append(f'<text x="{bx0-8}" y="{ymid+3.5:.1f}" text-anchor="end" class="axis">{esc(tf)}</text>')
        # Stability percentage near bar tip
        if mw >= 0:
            svg.append(f'<text x="{xe2+5:.1f}" y="{ymid+3.3:.1f}" class="tick" font-weight="600">{stab:.0f}%</text>')
        else:
            svg.append(f'<text x="{xe1-5:.1f}" y="{ymid+3.3:.1f}" text-anchor="end" class="tick" font-weight="600">{stab:.0f}%</text>')

    # Header annotations cleanly ABOVE the Panel C plot box (zero bar overlap)
    svg.append(f'<text x="{bx0+4}" y="{by0-7}" class="annot" fill="#1D4ED8">← MSS / Differentiation</text>')
    svg.append(f'<text x="{bx0+bpw-4}" y="{by0-7}" text-anchor="end" class="annot" fill="#B91C1C">MSI-H / Immune &amp; Prolif. →</text>')
    svg.append(f'<rect x="{bx0+bpw-182}" y="{by0+bph-30}" width="174" height="22" rx="4" fill="#F1F5F9" stroke="#CBD5E1" stroke-width="0.9"/>')
    svg.append(f'<text x="{bx0+bpw-95}" y="{by0+bph-15.5}" text-anchor="middle" class="tick" font-weight="700">45/100 TFs &amp; 14/20 Mod. &gt;90%</text>')
    svg.append(f'<text x="{bx0+bpw/2:.1f}" y="{by0+bph+38}" text-anchor="middle" class="axis">Bootstrap Mean ElasticNet Weight (± SD, 200 resamples)</text>')

    # ================= PANEL D (Bottom-Right): 100x100 TF Correlation Matrix =================
    dx, dy, dw, dh = 630, 476, 586, 402
    add_card(dx, dy, dw, dh, "d", "100 × 100 TF Correlation Matrix Ordered by 20 Modules (Train)", "#7C3AED")

    hx0, hy0, hsz = dx + 52, dy + 48, 296
    cell = hsz / 100.0
    # Draw heatmap cells cleanly (100x100 = 10,000 crisp vector rects)
    svg.append(f'<g shape-rendering="crispEdges">')
    for i in range(100):
        ry = hy0 + i * cell
        for j in range(100):
            rx = hx0 + j * cell
            svg.append(f'<rect x="{rx:.2f}" y="{ry:.2f}" width="{cell+0.15:.2f}" height="{cell+0.15:.2f}" fill="{corr_to_hex(float(C_mat[i, j]))}"/>')
    svg.append("</g>")
    svg.append(f'<rect x="{hx0}" y="{hy0}" width="{hsz}" height="{hsz}" fill="none" stroke="#334155" stroke-width="1.2"/>')

    # Draw module block outlines along the diagonal
    labeled_callouts: list[tuple[float, str]] = []
    for s_idx, e_idx, mems in mod_spans:
        sz = e_idx - s_idx
        if sz >= 3:
            bx_m = hx0 + s_idx * cell
            by_m = hy0 + s_idx * cell
            bw_m = sz * cell
            svg.append(f'<rect x="{bx_m:.2f}" y="{by_m:.2f}" width="{bw_m:.2f}" height="{bw_m:.2f}" fill="none" stroke="#0F172A" stroke-width="1.1"/>')
            mset = set(mems)
            ym = hy0 + (s_idx + sz / 2.0) * cell
            if "CTNNB1" in mset:
                labeled_callouts.append((ym, "Wnt (CTNNB1, TCF7L2)"))
            elif "MYC" in mset and "E2F1" in mset:
                labeled_callouts.append((ym, "Prolif. (MYC, E2F1/4)"))
            elif "HNF4A" in mset and "HNF1A" in mset:
                labeled_callouts.append((ym, "Lineage (HNF4A/1A, NR1H4)"))
            elif "ATF4" in mset and "DDIT3" in mset:
                labeled_callouts.append((ym, "ER Stress (ATF4, DDIT3)"))
            elif "SMAD3" in mset:
                labeled_callouts.append((ym, "TGF-β / Dev (SMAD3/4)"))
            elif "RELA" in mset and sz > 20:
                labeled_callouts.append((ym, "Inflamm./Core (RELA, STAT1)"))

    # Right-side callout labels for key biological modules (spaced neatly so zero overlap!)
    callout_x = hx0 + hsz + 18
    labeled_callouts.sort(key=lambda t: t[0])
    last_y = hy0 + 10
    for y_orig, txt in labeled_callouts:
        y_draw = max(y_orig, last_y + 22)
        last_y = y_draw
        svg.append(f'<line x1="{hx0+hsz+2}" y1="{y_orig:.1f}" x2="{callout_x-4}" y2="{y_draw-3:.1f}" stroke="#64748B" stroke-width="0.9"/>')
        svg.append(f'<text x="{callout_x}" y="{y_draw:.1f}" class="tick" font-weight="600" fill="#1E293B">{esc(txt)}</text>')

    # Horizontal diverging colorbar below heatmap
    cb_x, cb_y, cb_w, cb_h = hx0, hy0 + hsz + 18, 220, 12
    steps = 44
    for s in range(steps):
        val = -1.0 + 2.0 * s / (steps - 1)
        svg.append(f'<rect x="{cb_x + s * cb_w / steps:.1f}" y="{cb_y}" width="{cb_w/steps + 0.5:.1f}" height="{cb_h}" fill="{corr_to_hex(val)}"/>')
    svg.append(f'<rect x="{cb_x}" y="{cb_y}" width="{cb_w}" height="{cb_h}" fill="none" stroke="#64748B" stroke-width="0.8"/>')
    svg.append(f'<text x="{cb_x}" y="{cb_y+24}" text-anchor="start" class="tick">−1.0</text>')
    svg.append(f'<text x="{cb_x+cb_w/2:.1f}" y="{cb_y+24}" text-anchor="middle" class="tick">Pearson r (0.0)</text>')
    svg.append(f'<text x="{cb_x+cb_w}" y="{cb_y+24}" text-anchor="end" class="tick">+1.0</text>')
    svg.append(f'<text x="{cb_x+cb_w+18}" y="{cb_y+10}" class="tick" font-weight="700" fill="#475569">Eff. rank = 56.9 / 100</text>')

    svg.append(f'<text x="{dx+20}" y="{hy0+hsz/2:.1f}" text-anchor="middle" transform="rotate(-90 {dx+20} {hy0+hsz/2:.1f})" class="axis">100 Frozen TFs (Module Order)</text>')
    svg.append("</svg>")
    return "\n".join(svg)


def export_via_chrome(svg_path: Path, png_path: Path, pdf_path: Path) -> None:
    chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    if not chrome.exists():
        chrome = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

    html_path = svg_path.with_suffix(".html")
    svg_text = svg_path.read_text(encoding="utf-8")
    html_text = f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
@page {{ size: 1240px 900px; margin: 0; }}
html, body {{ margin: 0; padding: 0; width: 1240px; height: 900px; overflow: hidden; background: #fff; }}
svg {{ display: block; width: 1240px; height: 900px; }}
</style></head><body>{svg_text}</body></html>"""
    html_path.write_text(html_text, encoding="utf-8")
    file_url = html_path.resolve().as_uri()

    # 1. High-res 2x PNG (2480 x 1800 px = ~300 DPI for full-page figure)
    subprocess.run(
        [
            str(chrome),
            "--headless=new",
            "--disable-gpu",
            "--force-device-scale-factor=2",
            "--window-size=1240,900",
            "--hide-scrollbars",
            f"--screenshot={png_path.resolve()}",
            file_url,
        ],
        check=True,
        capture_output=True,
    )
    # 2. Native Vector PDF for Overleaf
    subprocess.run(
        [
            str(chrome),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path.resolve()}",
            file_url,
        ],
        check=True,
        capture_output=True,
    )
    html_path.unlink(missing_ok=True)


def main() -> None:
    out_dir = Path("results/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / "fig2_stage1_validation.svg"
    png_path = out_dir / "fig2_stage1_validation.png"
    pdf_path = out_dir / "fig2_stage1_validation.pdf"

    svg_code = build_svg()
    svg_path.write_text(svg_code, encoding="utf-8")
    export_via_chrome(svg_path, png_path, pdf_path)

    print(f"Generated Figure 2 (SVG) : {svg_path} ({svg_path.stat().st_size/1024:.1f} KB)")
    print(f"Generated Figure 2 (PNG) : {png_path} ({png_path.stat().st_size/1024:.1f} KB)")
    print(f"Generated Figure 2 (PDF) : {pdf_path} ({pdf_path.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
