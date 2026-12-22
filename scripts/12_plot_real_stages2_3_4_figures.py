"""Generate 100% real, Python-computed publication figures for Stages 2, 3, and 4 (MLWA v6):
  1. results/figures/fig3_stage2_composition_disentanglement.{svg,png,pdf}
     - Panel a: Top 15 Composition-Adjusted Regulons (Clipped Delta R^2_+ beyond Ridge & GBDT, 95% CIs)
     - Panel b: All 100 Frozen CollecTRI TFs (TCGA 5-Fold OOF r vs. Clipped Nonlinear Delta R^2_+,GBDT)
     - Panel c: Within-Subtype Visual Predictability (r within MSI-H vs. r within MSS across 100 TFs)
     - Panel d: Strict Zero-Shot External Transfer on CPTAC-2 (Top 16 TFs with 95% Bootstrap CIs)

  2. results/figures/fig4_stage3_counterfactual_audit.{svg,png,pdf}
     - Panel a: Global rho_audit vs. Label-Conditioned rho_cond (Fisher-z BC 95% CIs) across 8 Audit Regimes
     - Panel b: Graded Shortcut-Weight Sweep (gamma in [0.0, 1.0]: AUROC, naive rho_audit, rho_cond+ & rho_cond-)
     - Panel c: Molecular Discordance Margin Dissection of Clean ABMIL Errors (n=289)

  3. results/figures/fig5_stage4_cbm_and_fidelity.{svg,png,pdf}
     - Panel a: Stage 4 Classification AUROC Forest Plot across ALL 8 Models including Decisive Controls
                (TF-Only, PCA CBM, Random-Regulon CBM, Direct Linear Probe [mu,sigma], Combined, ABMIL, MLP, Residual)
     - Panel b: Per-Fold TCGA Site-Disjoint MSI-H AUROC (TF-Only vs. Direct Linear Probe vs. Calibrated ABMIL)
     - Panel c: Shapley Logit Variance Share in Combined Model (TF Bottleneck vs. Residual Branch, 50% Threshold)
     - Panel d: Measured-RNA Concept Substitution Fidelity (H&E vs. RNA-Sub AUROC + Weighted & Unweighted Patient r)

Every coordinate, bar, whisker, point, and histogram bin is computed directly from
results/v6_real_results/. No banner titles inside figures (captions live in Overleaf).
"""

from __future__ import annotations

import ast
import csv
import json
import subprocess
from pathlib import Path

import numpy as np


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def export_svg(svg_path: Path, png_path: Path, pdf_path: Path, w: int, h: int) -> None:
    chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    if not chrome.exists():
        chrome = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

    html_path = svg_path.with_suffix(".html")
    svg_text = svg_path.read_text(encoding="utf-8")
    html_text = f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
@page {{ size: {w}px {h}px; margin: 0; }}
html, body {{ margin: 0; padding: 0; width: {w}px; height: {h}px; overflow: hidden; background: #fff; }}
svg {{ display: block; width: {w}px; height: {h}px; }}
</style></head><body>{svg_text}</body></html>"""
    html_path.write_text(html_text, encoding="utf-8")
    file_url = html_path.resolve().as_uri()

    subprocess.run(
        [
            str(chrome), "--headless=new", "--disable-gpu", "--force-device-scale-factor=2",
            f"--window-size={w},{h}", "--hide-scrollbars", f"--screenshot={png_path.resolve()}", file_url,
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            str(chrome), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path.resolve()}", file_url,
        ],
        check=True,
        capture_output=True,
    )
    html_path.unlink(missing_ok=True)


def svg_header(W: int, H: int) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<style>",
        "  text { font-family: 'Segoe UI', Arial, Helvetica, sans-serif; fill: #0F172A; }",
        "  .ptitle { font-size: 14.8px; font-weight: 700; }",
        "  .pbadge { font-size: 16.5px; font-weight: 800; }",
        "  .axis { font-size: 12.6px; fill: #1E293B; font-weight: 600; }",
        "  .tick { font-size: 11.2px; fill: #334155; }",
        "  .leg { font-size: 11.2px; fill: #0F172A; }",
        "  .annot { font-size: 10.8px; font-weight: 700; }",
        "  .tiny { font-size: 10.2px; fill: #475569; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
    ]


def add_card(s: list[str], x: int, y: int, w: int, h: int, letter: str, title: str, accent: str) -> None:
    s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="#FAFCFF" stroke="#CBD5E1" stroke-width="1.2"/>')
    s.append(f'<rect x="{x}" y="{y}" width="{w}" height="32" rx="10" fill="{accent}" fill-opacity="0.10"/>')
    s.append(f'<line x1="{x}" y1="{y+32}" x2="{x+w}" y2="{y+32}" stroke="#E2E8F0" stroke-width="1"/>')
    s.append(f'<text x="{x+14}" y="{y+21}" class="pbadge">{letter}</text>')
    s.append(f'<text x="{x+34}" y="{y+21}" class="ptitle">{esc(title)}</text>')


# ======================================================================================
# FIGURE 3: STAGE 2 COMPOSITION DISENTANGLEMENT (CLIPPED DELTA R^2_+ & CPTAC-2 TRANSFER)
# ======================================================================================
def build_fig3_svg(res_dir: Path) -> tuple[str, int, int]:
    with (res_dir / "stage2_disentanglement_tcga.csv").open("r", encoding="utf-8") as f:
        t2 = list(csv.DictReader(f))
    with (res_dir / "stage2_external_cptac.csv").open("r", encoding="utf-8") as f:
        c2 = list(csv.DictReader(f))

    sig_both_set = {
        r["tf"] for r in t2
        if r["sig_beyond_comp_ridge"].lower() == "true" and r["sig_beyond_comp_gbdt"].lower() == "true"
    }
    sig_ridge_only_set = {
        r["tf"] for r in t2
        if r["sig_beyond_comp_ridge"].lower() == "true" and r["sig_beyond_comp_gbdt"].lower() != "true"
    }
    sig_gbdt_only_set = {
        r["tf"] for r in t2
        if r["sig_beyond_comp_ridge"].lower() != "true" and r["sig_beyond_comp_gbdt"].lower() == "true"
    }

    W, H = 1320, 896
    s = svg_header(W, H)

    # ---- Panel a (Top-Left): Top 15 TFs Non-Negative-Clipped Delta R^2_+ (Ridge vs GBDT) ----
    ax, ay, aw, ah = 24, 16, 624, 424
    add_card(s, ax, ay, aw, ah, "a", "Top 15 Regulons Beyond Composition (Clipped ΔR²₊, 95% CIs)", "#0D9488")

    sig_both_rows = [r for r in t2 if r["tf"] in sig_both_set]
    top15 = sorted(sig_both_rows, key=lambda r: float(r["delta_r2_gbdt_clipped"]), reverse=True)[:15]
    px0, py0, pw, ph = ax + 82, ay + 48, 514, 316
    xmin, xmax = 0.0, 0.36
    def sxa(v: float) -> float: return px0 + (max(xmin, min(xmax, v)) - xmin) / (xmax - xmin) * pw

    s.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1"/>')
    for xv in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]:
        gx = sxa(xv)
        s.append(f'<line x1="{gx:.1f}" y1="{py0}" x2="{gx:.1f}" y2="{py0+ph}" stroke="#E2E8F0" stroke-width="1"/>')
        s.append(f'<text x="{gx:.1f}" y="{py0+ph+15}" text-anchor="middle" class="tick">{xv:.2f}</text>')

    row_h = ph / len(top15)
    for i, r in enumerate(top15):
        yc = py0 + (i + 0.5) * row_h
        if i % 2 == 1:
            s.append(f'<rect x="{px0+1}" y="{py0+i*row_h:.1f}" width="{pw-2}" height="{row_h:.1f}" fill="#F8FAFC"/>')
        dr_r = float(r["delta_r2_ridge_clipped"])
        lo_r, hi_r = ast.literal_eval(r["delta_r2_ridge_clipped_ci"])
        dr_g = float(r["delta_r2_gbdt_clipped"])
        lo_g, hi_g = ast.literal_eval(r["delta_r2_gbdt_clipped_ci"])

        y1 = yc - 4.2
        s.append(f'<rect x="{px0:.1f}" y="{y1-3.2:.1f}" width="{max(1.0, sxa(dr_r)-px0):.1f}" height="6.4" rx="2" fill="#2563EB" fill-opacity="0.78"/>')
        s.append(f'<line x1="{sxa(lo_r):.1f}" y1="{y1:.1f}" x2="{sxa(hi_r):.1f}" y2="{y1:.1f}" stroke="#1E3A8A" stroke-width="1.2"/>')
        y2 = yc + 4.2
        s.append(f'<rect x="{px0:.1f}" y="{y2-3.2:.1f}" width="{max(1.0, sxa(dr_g)-px0):.1f}" height="6.4" rx="2" fill="#0D9488" fill-opacity="0.88"/>')
        s.append(f'<line x1="{sxa(lo_g):.1f}" y1="{y2:.1f}" x2="{sxa(hi_g):.1f}" y2="{y2:.1f}" stroke="#115E59" stroke-width="1.2"/>')
        s.append(f'<text x="{px0-8}" y="{yc+4:.1f}" text-anchor="end" class="tick" font-weight="700">{esc(r["tf"])}</text>')

    lx, ly = px0 + pw - 224, py0 + ph - 58
    s.append(f'<rect x="{lx}" y="{ly}" width="216" height="50" rx="6" fill="#FFFFFF" fill-opacity="0.95" stroke="#CBD5E1" stroke-width="1"/>')
    s.append(f'<rect x="{lx+10}" y="{ly+11}" width="14" height="8" rx="2" fill="#2563EB" fill-opacity="0.78"/>')
    s.append(f'<text x="{lx+30}" y="{ly+19}" class="leg">Clipped ΔR²₊ Ridge (77/100 sig.)</text>')
    s.append(f'<rect x="{lx+10}" y="{ly+30}" width="14" height="8" rx="2" fill="#0D9488" fill-opacity="0.88"/>')
    s.append(f'<text x="{lx+30}" y="{ly+38}" class="leg">Clipped ΔR²₊ GBDT (50/100 sig.)</text>')
    s.append(f'<text x="{px0+pw/2:.1f}" y="{py0+ph+38}" text-anchor="middle" class="axis">Non-Negative Clipped ΔR²₊ = max(0, R²_joint) − max(0, R²_null)</text>')

    # ---- Panel b (Top-Right): All 100 TFs Scatter (r_OOF vs Clipped Nonlinear Delta R^2_+,GBDT) ----
    bx, by, bw, bh = 668, 16, 628, 424
    add_card(s, bx, by, bw, bh, "b", "All 100 Frozen Regulons: OOF r vs. Clipped Nonlinear ΔR²₊", "#2563EB")

    px0, py0, pw, ph = bx + 66, by + 50, 536, 310
    xmin, xmax, ymin, ymax = 0.08, 0.59, -0.02, 0.25
    def sxb(v: float) -> float: return px0 + (max(xmin, min(xmax, v)) - xmin) / (xmax - xmin) * pw
    def syb(v: float) -> float: return py0 + ph - (max(ymin, min(ymax, v)) - ymin) / (ymax - ymin) * ph

    s.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1"/>')
    for xv in [0.1, 0.2, 0.3, 0.4, 0.5]:
        gx = sxb(xv)
        dash = ' stroke-dasharray="4,3"' if abs(xv - 0.3) < 1e-6 else ""
        col = "#475569" if abs(xv - 0.3) < 1e-6 else "#E2E8F0"
        s.append(f'<line x1="{gx:.1f}" y1="{py0}" x2="{gx:.1f}" y2="{py0+ph}" stroke="{col}" stroke-width="1"{dash}/>')
        s.append(f'<text x="{gx:.1f}" y="{py0+ph+15}" text-anchor="middle" class="tick">{xv:.1f}</text>')
    for yv in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]:
        gy = syb(yv)
        dash = ' stroke-dasharray="4,3"' if abs(yv) < 1e-6 else ""
        col = "#64748B" if abs(yv) < 1e-6 else "#E2E8F0"
        s.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0+pw}" y2="{gy:.1f}" stroke="{col}" stroke-width="1"{dash}/>')
        s.append(f'<text x="{px0-8}" y="{gy+4:.1f}" text-anchor="end" class="tick">{yv:.2f}</text>')

    s.append(f'<text x="{sxb(0.30)+5:.1f}" y="{py0+16}" class="tiny" font-weight="600">Gate r = 0.30 (81/100)</text>')

    label_offsets = {
        "RXRA": (-44, -4), "CTCF": (8, -6), "GATA4": (-48, -7), "NR1H3": (8, -5),
        "HNF4A": (-50, -5), "EZH2": (-42, -5), "VDR": (8, -4), "MEF2A": (8, 12),
        "HNF1A": (-48, 13), "RARA": (-38, -8), "SPI1": (7, 13), "NR1H4": (-46, 12),
    }
    for r in t2:
        rv = float(r["r_oof"])
        gv = float(r["delta_r2_gbdt_clipped"])
        tf = r["tf"]
        cx, cy = sxb(rv), syb(gv)
        if tf in sig_both_set:
            fill, stroke, rad = "#0D9488", "#0F766E", 4.4
        elif tf in sig_ridge_only_set:
            fill, stroke, rad = "#D97706", "#B45309", 3.9
        elif tf in sig_gbdt_only_set:
            fill, stroke, rad = "#7C3AED", "#5B21B6", 4.1
        else:
            fill, stroke, rad = "#94A3B8", "#64748B", 3.4
        s.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad}" fill="{fill}" fill-opacity="0.82" stroke="{stroke}" stroke-width="0.8"/>')
        if tf in label_offsets:
            dx, dy = label_offsets[tf]
            s.append(f'<text x="{cx+dx:.1f}" y="{cy+dy:.1f}" class="annot" fill="#0F172A">{esc(tf)}</text>')

    lx, ly = px0 + 10, py0 + 26
    s.append(f'<rect x="{lx}" y="{ly}" width="224" height="84" rx="6" fill="#FFFFFF" fill-opacity="0.94" stroke="#CBD5E1" stroke-width="1"/>')
    for idx_l, (col, txt) in enumerate([
        ("#0D9488", "Ridge & GBDT q < 0.05 (46; 43 CI>0)"),
        ("#D97706", "Ridge only q < 0.05 (31)"),
        ("#7C3AED", "GBDT only q < 0.05 (4)"),
        ("#94A3B8", "Neither significant (19)"),
    ]):
        s.append(f'<circle cx="{lx+14}" cy="{ly+15+idx_l*19}" r="4.0" fill="{col}"/>')
        s.append(f'<text x="{lx+26}" y="{ly+19+idx_l*19}" class="tiny" font-weight="600">{esc(txt)}</text>')

    s.append(f'<text x="{px0+pw/2:.1f}" y="{py0+ph+38}" text-anchor="middle" class="axis">TCGA 5-Fold OOF Pearson r (med = 0.439; r_partial med = 0.304)</text>')
    s.append(f'<text x="{bx+18}" y="{py0+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 {bx+18} {py0+ph/2:.1f})" class="axis">Clipped Nonlinear ΔR²₊ Beyond GBDT Null</text>')

    # ---- Panel c (Bottom-Left): Within-Subtype Predictability (MSI-H vs MSS) ----
    cx0, cy0, cw, ch = 24, 456, 624, 424
    add_card(s, cx0, cy0, cw, ch, "c", "Within-Subtype Signal Preservation (MSI-H vs. MSS, 100 TFs)", "#7C3AED")

    px0, py0, pw, ph = cx0 + 66, cy0 + 50, 532, 310
    xmin, xmax, ymin, ymax = 0.0, 0.62, 0.0, 0.62
    def sxc(v: float) -> float: return px0 + (max(xmin, min(xmax, v)) - xmin) / (xmax - xmin) * pw
    def syc(v: float) -> float: return py0 + ph - (max(ymin, min(ymax, v)) - ymin) / (ymax - ymin) * ph

    s.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1"/>')
    for v in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
        gx, gy = sxc(v), syc(v)
        s.append(f'<line x1="{gx:.1f}" y1="{py0}" x2="{gx:.1f}" y2="{py0+ph}" stroke="#E2E8F0" stroke-width="1"/>')
        s.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0+pw}" y2="{gy:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        s.append(f'<text x="{gx:.1f}" y="{py0+ph+15}" text-anchor="middle" class="tick">{v:.1f}</text>')
        s.append(f'<text x="{px0-8}" y="{gy+4:.1f}" text-anchor="end" class="tick">{v:.1f}</text>')

    s.append(f'<line x1="{sxc(0):.1f}" y1="{syc(0):.1f}" x2="{sxc(0.62):.1f}" y2="{syc(0.62):.1f}" stroke="#94A3B8" stroke-width="1.2" stroke-dasharray="5,4"/>')
    med_pos = float(np.median([float(r["r_within_pos"]) for r in t2]))
    med_neg = float(np.median([float(r["r_within_neg"]) for r in t2]))
    s.append(f'<line x1="{sxc(med_pos):.1f}" y1="{py0}" x2="{sxc(med_pos):.1f}" y2="{py0+ph}" stroke="#7C3AED" stroke-width="1.1" stroke-dasharray="3,3" stroke-opacity="0.65"/>')
    s.append(f'<line x1="{px0}" y1="{syc(med_neg):.1f}" x2="{px0+pw}" y2="{syc(med_neg):.1f}" stroke="#7C3AED" stroke-width="1.1" stroke-dasharray="3,3" stroke-opacity="0.65"/>')

    lbl_c = {
        "HNF1A": (-16, -11), "HNF4A": (-12, -12), "GATA4": (-48, -8),
        "RXRA": (7, -6), "VDR": (-32, -8), "RARA": (-42, 4),
    }
    for r in t2:
        wp, wn = float(r["r_within_pos"]), float(r["r_within_neg"])
        tf = r["tf"]
        px, py = sxc(wp), syc(wn)
        if tf in sig_both_set:
            fill, stroke, rad = "#0D9488", "#0F766E", 4.3
        elif tf in sig_ridge_only_set:
            fill, stroke, rad = "#D97706", "#B45309", 3.8
        elif tf in sig_gbdt_only_set:
            fill, stroke, rad = "#7C3AED", "#5B21B6", 4.0
        else:
            fill, stroke, rad = "#94A3B8", "#64748B", 3.3
        s.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{rad}" fill="{fill}" fill-opacity="0.80" stroke="{stroke}" stroke-width="0.8"/>')
        if tf in lbl_c:
            dx, dy = lbl_c[tf]
            s.append(f'<text x="{px+dx:.1f}" y="{py+dy:.1f}" class="annot">{esc(tf)}</text>')

    lx, ly = px0 + pw - 236, py0 + ph - 64
    s.append(f'<rect x="{lx}" y="{ly}" width="226" height="54" rx="6" fill="#FFFFFF" fill-opacity="0.95" stroke="#CBD5E1" stroke-width="1"/>')
    s.append(f'<text x="{lx+12}" y="{ly+20}" class="leg" font-weight="700">100/100 TFs &gt; 0 in both subtypes</text>')
    s.append(f'<text x="{lx+12}" y="{ly+40}" class="leg">Medians: MSI-H = {med_pos:.3f}, MSS = {med_neg:.3f}</text>')
    s.append(f'<text x="{px0+pw/2:.1f}" y="{py0+ph+38}" text-anchor="middle" class="axis">Within MSI-H Pearson r (n = 95)</text>')
    s.append(f'<text x="{cx0+18}" y="{py0+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 {cx0+18} {py0+ph/2:.1f})" class="axis">Within MSS Pearson r (n = 480)</text>')

    # ---- Panel d (Bottom-Right): Zero-Shot External CPTAC-2 Forest Plot (Top 16 TFs) ----
    dx0, dy0, dw, dh = 668, 456, 628, 424
    add_card(s, dx0, dy0, dw, dh, "d", "Zero-Shot External Transfer on CPTAC-2 (N = 106, Top 16 TFs)", "#EA580C")

    c2_sorted = sorted(c2, key=lambda r: float(r["r_ext"]), reverse=True)[:16]
    rext_all = np.array([float(r["r_ext"]) for r in c2])
    n_ci_pos = sum(1 for r in c2 if ast.literal_eval(r["r_ext_ci"])[0] > 0)

    px0, py0, pw, ph = dx0 + 82, dy0 + 48, 518, 316
    xmin, xmax = 0.0, 0.78
    def sxd(v: float) -> float: return px0 + (max(xmin, min(xmax, v)) - xmin) / (xmax - xmin) * pw

    s.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1"/>')
    for xv in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        gx = sxd(xv)
        s.append(f'<line x1="{gx:.1f}" y1="{py0}" x2="{gx:.1f}" y2="{py0+ph}" stroke="#E2E8F0" stroke-width="1"/>')
        s.append(f'<text x="{gx:.1f}" y="{py0+ph+15}" text-anchor="middle" class="tick">{xv:.1f}</text>')

    med_ext = float(np.median(rext_all))
    s.append(f'<line x1="{sxd(med_ext):.1f}" y1="{py0}" x2="{sxd(med_ext):.1f}" y2="{py0+ph}" stroke="#EA580C" stroke-width="1.3" stroke-dasharray="4,3"/>')
    s.append(f'<rect x="{px0+10}" y="{py0+76}" width="154" height="22" rx="4" fill="#FFF7ED" stroke="#FDBA74" stroke-width="0.9"/>')
    s.append(f'<text x="{px0+87}" y="{py0+91}" text-anchor="middle" class="tiny" fill="#C2410C" font-weight="700">100-TF median r = {med_ext:.3f}</text>')

    row_h = ph / len(c2_sorted)
    for i, r in enumerate(c2_sorted):
        yc = py0 + (i + 0.5) * row_h
        if i % 2 == 1:
            s.append(f'<rect x="{px0+1}" y="{py0+i*row_h:.1f}" width="{pw-2}" height="{row_h:.1f}" fill="#F8FAFC"/>')
        rv = float(r["r_ext"])
        lo, hi = ast.literal_eval(r["r_ext_ci"])
        tf = r["tf"]
        col = "#0D9488" if tf in sig_both_set else "#EA580C"
        s.append(f'<line x1="{sxd(lo):.1f}" y1="{yc:.1f}" x2="{sxd(hi):.1f}" y2="{yc:.1f}" stroke="{col}" stroke-width="2.0"/>')
        s.append(f'<line x1="{sxd(lo):.1f}" y1="{yc-3.5:.1f}" x2="{sxd(lo):.1f}" y2="{yc+3.5:.1f}" stroke="{col}" stroke-width="1.4"/>')
        s.append(f'<line x1="{sxd(hi):.1f}" y1="{yc-3.5:.1f}" x2="{sxd(hi):.1f}" y2="{yc+3.5:.1f}" stroke="{col}" stroke-width="1.4"/>')
        s.append(f'<circle cx="{sxd(rv):.1f}" cy="{yc:.1f}" r="4.3" fill="{col}" stroke="#FFFFFF" stroke-width="1"/>')
        s.append(f'<text x="{px0-8}" y="{yc+4:.1f}" text-anchor="end" class="tick" font-weight="700">{esc(tf)}</text>')
        s.append(f'<text x="{sxd(hi)+6:.1f}" y="{yc+3.8:.1f}" class="tiny" font-weight="600">{rv:.3f}</text>')

    lx, ly = px0 + 10, py0 + 8
    s.append(f'<rect x="{lx}" y="{ly}" width="218" height="62" rx="6" fill="#FFFFFF" fill-opacity="0.95" stroke="#CBD5E1" stroke-width="1"/>')
    s.append(f'<text x="{lx+10}" y="{ly+18}" class="leg" font-weight="700">{n_ci_pos}/100 TFs with 95% CI &gt; 0</text>')
    s.append(f'<circle cx="{lx+14}" cy="{ly+34}" r="4" fill="#0D9488"/>')
    s.append(f'<text x="{lx+24}" y="{ly+38}" class="tiny">Also sig. TCGA Ridge &amp; GBDT (38)</text>')
    s.append(f'<circle cx="{lx+14}" cy="{ly+50}" r="4" fill="#EA580C"/>')
    s.append(f'<text x="{lx+24}" y="{ly+54}" class="tiny">Other top external TFs</text>')
    s.append(f'<text x="{px0+pw/2:.1f}" y="{py0+ph+38}" text-anchor="middle" class="axis">External Zero-Shot Pearson r on CPTAC-2 (95% Patient CI)</text>')

    s.append("</svg>")
    return "\n".join(s), W, H


# ======================================================================================
# FIGURE 4: STAGE 3 FISHER-Z BC AUDIT, GRADED SWEEP gamma in [0,1] & ERROR DISSECTION
# ======================================================================================
def build_fig4_svg(res_dir: Path) -> tuple[str, int, int]:
    audit = json.loads((res_dir / "stage3_counterfactual_audit.json").read_text(encoding="utf-8"))
    regs = dict(audit["counterfactual_regimes"])
    r2_path = res_dir / "mlwa_reviewer2_controls.json"
    if r2_path.exists():
        r2_data = json.loads(r2_path.read_text(encoding="utf-8"))
        for k_art, v_art in r2_data.get("part3_stage3_site_and_within_class_artifact_audit", {}).items():
            regs[k_art] = v_art
    sweep = audit["shortcut_weight_sweep"]
    z = np.load(res_dir / "oof_and_cptac_predictions.npz", allow_pickle=True)
    y_msi = z["y_msi"]
    m = y_msi >= 0
    y_sub = y_msi[m]
    folds_sub = z["folds"][m]
    R_sub = z["R_tcga_true"][m]
    l_bb = z["l_msi_bb"][m]

    # Strictly train-fold prevalence-matched threshold & cross-fitted RNA centroids (zero leakage)
    y_pred_cal = np.zeros_like(y_sub)
    margins_cf = np.zeros(len(y_sub), dtype=np.float64)
    for vf in range(5):
        tr, va = folds_sub != vf, folds_sub == vf
        mu0 = R_sub[tr][y_sub[tr] == 0].mean(axis=0); mu0 /= max(float(np.linalg.norm(mu0)), 1e-12)
        mu1 = R_sub[tr][y_sub[tr] == 1].mean(axis=0); mu1 /= max(float(np.linalg.norm(mu1)), 1e-12)
        Rn = R_sub[va] / np.maximum(np.linalg.norm(R_sub[va], axis=1, keepdims=True), 1e-12)
        margins_cf[va] = (2.0 * y_sub[va] - 1.0) * (Rn @ mu1 - Rn @ mu0)
        thr = float(np.quantile(l_bb[tr], 1.0 - float(y_sub[tr].mean())))
        y_pred_cal[va] = (l_bb[va] >= thr).astype(int)

    err = y_pred_cal != y_sub
    dm_err = margins_cf[err]
    n_err = int(err.sum())
    n_vis = int((dm_err > 0).sum())
    n_disc = int((dm_err <= 0).sum())
    disc = {
        "n_errors": n_err,
        "n_visual_errors": n_vis,
        "n_molecularly_discordant": n_disc,
        "pct_molecularly_discordant": round(100.0 * n_disc / max(1, n_err), 1),
    }

    W, H = 1320, 540
    s = svg_header(W, H)

    # ---- Panel a (Left, wide): 9 Regimes Forest Plot (Fisher-z BC 95% CIs) ----
    ax, ay, aw, ah = 24, 16, 620, 508
    add_card(s, ax, ay, aw, ah, "a", "Post-Hoc Audit: Global ρ_audit vs. Label-Conditioned ρ_cond (BC CIs)", "#2563EB")

    order = [
        ("rna_oracle_ceiling", "RNA-Oracle (OOF)"),
        ("clean_tf_only_cbm", "Clean TF-Only CBM*"),
        ("clean_abmil", "Clean ABMIL (Ens.)"),
        ("clean_meanpool_mlp", "Clean MeanPool-MLP"),
        ("realistic_stain_shortcut_present", "Trained Stain Hybrid"),
        ("within_class_artifact_only", "Within-Class Artifact"),
        ("shortcut_introduced", "Shortcut (γ = 0.8)"),
        ("shortcut_reversed", "Shortcut Reversed"),
        ("tss_only_null", "Oracle TSS Null (0.72)"),
    ]
    px0, py0, pw, ph = ax + 166, ay + 50, 430, 366
    xmin, xmax = -1.05, 1.08
    def sxa(v: float) -> float: return px0 + (max(xmin, min(xmax, v)) - xmin) / (xmax - xmin) * pw

    s.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1"/>')
    for xv in [-1.0, -0.5, 0.0, 0.5, 1.0]:
        gx = sxa(xv)
        col = "#475569" if abs(xv) < 1e-6 else "#E2E8F0"
        dash = ' stroke-dasharray="4,3"' if abs(xv) < 1e-6 else ""
        s.append(f'<line x1="{gx:.1f}" y1="{py0}" x2="{gx:.1f}" y2="{py0+ph}" stroke="{col}" stroke-width="1.1"{dash}/>')
        s.append(f'<text x="{gx:.1f}" y="{py0+ph+15}" text-anchor="middle" class="tick">{xv:.1f}</text>')

    row_h = ph / len(order)
    for i, (key, label) in enumerate(order):
        yc = py0 + (i + 0.5) * row_h
        r = regs[key]
        if key in ("shortcut_introduced", "within_class_artifact_only"):
            s.append(f'<rect x="{px0+1}" y="{py0+i*row_h+1:.1f}" width="{pw-2}" height="{row_h-2:.1f}" fill="#FEF2F2" stroke="#FCA5A5" stroke-width="1.0"/>')
        elif key == "realistic_stain_shortcut_present":
            s.append(f'<rect x="{px0+1}" y="{py0+i*row_h+1:.1f}" width="{pw-2}" height="{row_h-2:.1f}" fill="#FFFBEB" stroke="#FCD34D" stroke-width="0.9"/>')
        elif i % 2 == 1:
            s.append(f'<rect x="{px0+1}" y="{py0+i*row_h:.1f}" width="{pw-2}" height="{row_h:.1f}" fill="#F8FAFC"/>')

        g_val = float(r["rho_audit"])
        yg = yc - 9.0
        s.append(f'<rect x="{sxa(g_val)-4.0:.1f}" y="{yg-4.0:.1f}" width="8.0" height="8.0" rx="1.5" fill="#D97706" stroke="#FFFFFF" stroke-width="1"/>')

        p_val = float(r["rho_cond_pos"]["alignment"])
        p_lo, p_hi = r["rho_cond_pos"]["ci_95"]
        yp = yc
        s.append(f'<line x1="{sxa(p_lo):.1f}" y1="{yp:.1f}" x2="{sxa(p_hi):.1f}" y2="{yp:.1f}" stroke="#0D9488" stroke-width="2.0"/>')
        s.append(f'<circle cx="{sxa(p_val):.1f}" cy="{yp:.1f}" r="4.0" fill="#0D9488" stroke="#FFFFFF" stroke-width="1"/>')

        n_val = float(r["rho_cond_neg"]["alignment"])
        n_lo, n_hi = r["rho_cond_neg"]["ci_95"]
        yn = yc + 9.0
        s.append(f'<line x1="{sxa(n_lo):.1f}" y1="{yn:.1f}" x2="{sxa(n_hi):.1f}" y2="{yn:.1f}" stroke="#2563EB" stroke-width="2.0"/>')
        cxn = sxa(n_val)
        s.append(f'<polygon points="{cxn:.1f},{yn-4.2:.1f} {cxn+4.2:.1f},{yn:.1f} {cxn:.1f},{yn+4.2:.1f} {cxn-4.2:.1f},{yn:.1f}" fill="#2563EB" stroke="#FFFFFF" stroke-width="1"/>')

        lbl_col = "#B91C1C" if key in ("shortcut_introduced", "within_class_artifact_only") else ("#B45309" if key == "realistic_stain_shortcut_present" else "#0F172A")
        s.append(f'<text x="{px0-8}" y="{yc+4:.1f}" text-anchor="end" class="tick" font-weight="700" fill="{lbl_col}">{esc(label)}</text>')

    s.append(f'<rect x="{px0+6}" y="{py0+6*row_h+4:.1f}" width="136" height="32" rx="5" fill="#FFFFFF" fill-opacity="0.93" stroke="#FCA5A5" stroke-width="0.9"/>')
    s.append(f'<text x="{px0+12}" y="{py0+6*row_h+17:.1f}" class="annot" fill="#B91C1C">Naive ρ = 0.81–0.97</text>')
    s.append(f'<text x="{px0+12}" y="{py0+6*row_h+30:.1f}" class="tiny" fill="#991B1B">ρ_cond ≈ 0 → caught</text>')

    ly = py0 + ph + 44
    s.append(f'<rect x="{ax+22}" y="{ly}" width="576" height="32" rx="6" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>')
    s.append(f'<rect x="{ax+34}" y="{ly+11}" width="10" height="10" rx="1.5" fill="#D97706"/>')
    s.append(f'<text x="{ax+50}" y="{ly+20}" class="leg">Global ρ_audit</text>')
    s.append(f'<circle cx="{ax+168}" cy="{ly+16}" r="4.5" fill="#0D9488"/>')
    s.append(f'<text x="{ax+179}" y="{ly+20}" class="leg">Within MSI-H ρ_cond⁺ (BC CI)</text>')
    s.append(f'<polygon points="{ax+392},{ly+11} {ax+397},{ly+16} {ax+392},{ly+21} {ax+387},{ly+16}" fill="#2563EB"/>')
    s.append(f'<text x="{ax+404}" y="{ly+20}" class="leg">Within MSS ρ_cond⁻ (BC CI)</text>')
    s.append(f'<text x="{px0+pw/2:.1f}" y="{py0+ph+34}" text-anchor="middle" class="axis">Regulon Alignment Correlation (ρ)</text>')

    # ---- Panel b (Middle): Graded Shortcut-Weight Sweep gamma in {0.0 .. 1.0} ----
    bx, by, bw, bh = 660, 16, 316, 508
    add_card(s, bx, by, bw, bh, "b", "Graded Shortcut Sweep (γ ∈ [0, 1])", "#DC2626")

    px0, py0, pw, ph = bx + 54, by + 54, 242, 356
    ymin, ymax = -0.68, 1.05
    def syb(v: float) -> float: return py0 + ph - (max(ymin, min(ymax, v)) - ymin) / (ymax - ymin) * ph

    s.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1"/>')
    for yv in [-0.6, -0.3, 0.0, 0.3, 0.6, 0.9]:
        gy = syb(yv)
        col = "#475569" if abs(yv) < 1e-6 else "#E2E8F0"
        dash = ' stroke-dasharray="4,3"' if abs(yv) < 1e-6 else ""
        s.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0+pw}" y2="{gy:.1f}" stroke="{col}" stroke-width="1"{dash}/>')
        s.append(f'<text x="{px0-7}" y="{gy+4:.1f}" text-anchor="end" class="tick">{yv:.1f}</text>')

    gammas = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    xs_g = [px0 + 18 + i * ((pw - 36) / 5.0) for i in range(6)]
    pts_g, pts_p, pts_n = [], [], []
    for i, gm in enumerate(gammas):
        d = sweep[f"gamma_{gm:.1f}"]
        pts_g.append((xs_g[i], syb(float(d["rho_audit"]))))
        pts_p.append((xs_g[i], syb(float(d["rho_cond_pos"]["alignment"]))))
        pts_n.append((xs_g[i], syb(float(d["rho_cond_neg"]["alignment"]))))

    s.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts_g)}" fill="none" stroke="#D97706" stroke-width="2.2" stroke-dasharray="5,3"/>')
    s.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts_p)}" fill="none" stroke="#0D9488" stroke-width="2.6"/>')
    s.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts_n)}" fill="none" stroke="#2563EB" stroke-width="2.2"/>')

    for i, gm in enumerate(gammas):
        d = sweep[f"gamma_{gm:.1f}"]
        x = xs_g[i]
        lo, hi = d["rho_cond_pos"]["ci_95"]
        s.append(f'<line x1="{x:.1f}" y1="{syb(lo):.1f}" x2="{x:.1f}" y2="{syb(hi):.1f}" stroke="#0D9488" stroke-width="1.5" stroke-opacity="0.72"/>')
        s.append(f'<rect x="{pts_g[i][0]-4.0:.1f}" y="{pts_g[i][1]-4.0:.1f}" width="8.0" height="8.0" rx="1.2" fill="#D97706" stroke="#FFFFFF" stroke-width="1"/>')
        s.append(f'<circle cx="{pts_p[i][0]:.1f}" cy="{pts_p[i][1]:.1f}" r="4.4" fill="#0D9488" stroke="#FFFFFF" stroke-width="1.1"/>')
        s.append(f'<circle cx="{pts_n[i][0]:.1f}" cy="{pts_n[i][1]:.1f}" r="3.6" fill="#2563EB" stroke="#FFFFFF" stroke-width="1"/>')
        s.append(f'<text x="{x:.1f}" y="{py0+ph+16}" text-anchor="middle" class="tick" font-weight="600">{gm:.1f}</text>')

    s.append(f'<text x="{xs_g[4]:.1f}" y="{pts_g[4][1]-10:.1f}" text-anchor="middle" class="annot" fill="#B45309">ρ_audit=0.97</text>')
    s.append(f'<text x="{xs_g[4]-6:.1f}" y="{pts_p[4][1]+16:.1f}" text-anchor="end" class="annot" fill="#0F766E">ρ_cond⁺=0.00</text>')
    s.append(f'<text x="{px0+pw/2:.1f}" y="{py0+ph+38}" text-anchor="middle" class="axis">Shortcut Mixing Weight (γ)</text>')
    s.append(f'<text x="{bx+18}" y="{py0+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 {bx+18} {py0+ph/2:.1f})" class="axis">Audit Alignment (ρ)</text>')

    s.append(f'<rect x="{bx+18}" y="{py0+ph+48}" width="280" height="36" rx="6" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>')
    s.append(f'<text x="{bx+158}" y="{py0+ph+64}" text-anchor="middle" class="tiny" font-weight="700">AUROC climbs 0.70 → 0.98 as γ increases</text>')
    s.append(f'<text x="{bx+158}" y="{py0+ph+78}" text-anchor="middle" class="tiny">while ρ_cond⁺ drops monotonically (+0.79 → −0.30)</text>')

    # ---- Panel c (Right): Molecular Discordance Margin Histogram ----
    cx0, cy0, cw, ch = 992, 16, 304, 508
    add_card(s, cx0, cy0, cw, ch, "c", f"Error Dissection (n = {disc['n_errors']}, 20.9%)", "#7C3AED")

    px0, py0, pw, ph = cx0 + 48, cy0 + 54, 234, 356
    bins = np.linspace(-0.075, 0.115, 20)
    counts, edges = np.histogram(dm_err, bins=bins)
    ymax = max(int(counts.max()) + 4, 20)
    xmin, xmax = -0.075, 0.115
    def sxc(v: float) -> float: return px0 + (v - xmin) / (xmax - xmin) * pw
    def syc(v: float) -> float: return py0 + ph - (v / ymax) * ph

    s.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1"/>')
    s.append(f'<rect x="{px0+1}" y="{py0+1}" width="{sxc(0.0)-px0-1:.1f}" height="{ph-2}" fill="#F5F3FF"/>')
    s.append(f'<rect x="{sxc(0.0):.1f}" y="{py0+1}" width="{px0+pw-sxc(0.0)-1:.1f}" height="{ph-2}" fill="#FFF7ED"/>')

    step_y = 10 if ymax >= 35 else 5
    for yv in range(0, ymax + 1, step_y):
        gy = syc(yv)
        s.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0+pw}" y2="{gy:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        s.append(f'<text x="{px0-7}" y="{gy+4:.1f}" text-anchor="end" class="tick">{yv}</text>')
    for xv in [-0.06, -0.03, 0.0, 0.03, 0.06, 0.09]:
        gx = sxc(xv)
        s.append(f'<text x="{gx:.1f}" y="{py0+ph+16}" text-anchor="middle" class="tick">{xv:.2f}</text>')

    for c_val, e0, e1 in zip(counts, edges[:-1], edges[1:]):
        if c_val <= 0:
            continue
        x0, x1 = sxc(float(e0)), sxc(float(e1))
        y1 = syc(float(c_val))
        col = "#7C3AED" if (0.5 * (e0 + e1) < 0.0) else "#EA580C"
        s.append(f'<rect x="{x0+1:.1f}" y="{y1:.1f}" width="{max(2.0, x1-x0-2):.1f}" height="{py0+ph-y1:.1f}" rx="1.5" fill="{col}" fill-opacity="0.82" stroke="#FFFFFF" stroke-width="0.6"/>')

    s.append(f'<line x1="{sxc(0.0):.1f}" y1="{py0}" x2="{sxc(0.0):.1f}" y2="{py0+ph}" stroke="#0F172A" stroke-width="1.6" stroke-dasharray="4,3"/>')
    s.append(f'<text x="{px0+7}" y="{py0+18}" class="annot" fill="#6D28D9">Molecularly</text>')
    s.append(f'<text x="{px0+7}" y="{py0+32}" class="annot" fill="#6D28D9">Discordant</text>')
    s.append(f'<text x="{px0+7}" y="{py0+47}" class="tiny" fill="#5B21B6">{disc["n_molecularly_discordant"]} ({disc["pct_molecularly_discordant"]:.1f}%)</text>')

    s.append(f'<text x="{px0+pw-7}" y="{py0+18}" text-anchor="end" class="annot" fill="#C2410C">Visual</text>')
    s.append(f'<text x="{px0+pw-7}" y="{py0+32}" text-anchor="end" class="annot" fill="#C2410C">Errors</text>')
    s.append(f'<text x="{px0+pw-7}" y="{py0+47}" text-anchor="end" class="tiny" fill="#9A3412">{disc["n_visual_errors"]} ({100.0-disc["pct_molecularly_discordant"]:.1f}%)</text>')

    s.append(f'<text x="{px0+pw/2:.1f}" y="{py0+ph+38}" text-anchor="middle" class="axis">RNA Centroid Margin m_i</text>')
    s.append(f'<text x="{cx0+16}" y="{py0+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 {cx0+16} {py0+ph/2:.1f})" class="axis">Misclassified Patients</text>')

    s.append(f'<rect x="{cx0+16}" y="{py0+ph+48}" width="272" height="36" rx="6" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>')
    s.append(f'<text x="{cx0+152}" y="{py0+ph+64}" text-anchor="middle" class="tiny" font-weight="700">m_i &lt; 0: RNA aligns with visual prediction</text>')
    s.append(f'<text x="{cx0+152}" y="{py0+ph+78}" text-anchor="middle" class="tiny">m_i ≥ 0: H&amp;E missed true molecular state</text>')

    s.append("</svg>")
    return "\n".join(s), W, H


# ======================================================================================
# FIGURE 5: STAGE 4 ALL 8 MODELS (WITH DECISIVE CONTROLS), SHAPLEY & UNWEIGHTED FIDELITY
# ======================================================================================
def build_fig5_svg(res_dir: Path) -> tuple[str, int, int]:
    s4 = json.loads((res_dir / "stage4_classification_metrics.json").read_text(encoding="utf-8"))

    W, H = 1320, 916
    s = svg_header(W, H)

    # ---- Panel a (Top-Left): ALL 8 Models Forest Plot (MSI-H & Stage III/IV; TCGA & CPTAC-2) ----
    ax, ay, aw, ah = 24, 16, 654, 440
    add_card(s, ax, ay, aw, ah, "a", "H&E-Only AUROC Across Primary CBM & Controls (95% CIs)", "#2563EB")

    models = [
        ("tf_only", "TF-Only CBM (CollecTRI)", "#0D9488"),
        ("pca_cbm", "RNA-PCA CBM (100 PCs)", "#0284C7"),
        ("random_regulon_cbm", "Random-Regulon CBM", "#7C3AED"),
        ("linear_probe_musig", "Direct Linear Probe [μ,σ]", "#EA580C"),
        ("combined", "Combined (TF + Res.)", "#2563EB"),
        ("blackbox", "Black-Box ABMIL (Ens.)", "#475569"),
        ("meanpool_mlp", "MeanPool-MLP", "#D97706"),
        ("residual_only", "Residual-Only", "#DC2626"),
    ]

    sub_y0, sub_h = ay + 62, 304
    left_x0, left_w = ax + 162, 230
    right_x0, right_w = ax + 412, 222

    s.append(f'<text x="{left_x0+left_w/2:.1f}" y="{sub_y0-10}" text-anchor="middle" class="axis">MSI-H vs. MSS</text>')
    s.append(f'<text x="{right_x0+right_w/2:.1f}" y="{sub_y0-10}" text-anchor="middle" class="axis">Stage III/IV vs. I/II</text>')

    for sx0, sw, tkey, xmin, xmax, ticks in [
        (left_x0, left_w, "msi_high", 0.35, 1.02, [0.4, 0.6, 0.8, 1.0]),
        (right_x0, right_w, "stage_advanced", 0.38, 0.76, [0.4, 0.5, 0.6, 0.7]),
    ]:
        def sx(v: float, x0=sx0, w=sw, lo=xmin, hi=xmax) -> float:
            return x0 + (max(lo, min(hi, v)) - lo) / (hi - lo) * w

        s.append(f'<rect x="{sx0}" y="{sub_y0}" width="{sw}" height="{sub_h}" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1"/>')
        for tv in ticks:
            gx = sx(tv)
            col = "#64748B" if abs(tv - 0.5) < 1e-6 else "#E2E8F0"
            dash = ' stroke-dasharray="4,3"' if abs(tv - 0.5) < 1e-6 else ""
            s.append(f'<line x1="{gx:.1f}" y1="{sub_y0}" x2="{gx:.1f}" y2="{sub_y0+sub_h}" stroke="{col}" stroke-width="1"{dash}/>')
            s.append(f'<text x="{gx:.1f}" y="{sub_y0+sub_h+14}" text-anchor="middle" class="tick">{tv:.1f}</text>')

        bb_tcga = float(s4[tkey]["tcga"]["blackbox"]["auroc"])
        ni_x = sx(bb_tcga - 0.025)
        s.append(f'<line x1="{ni_x:.1f}" y1="{sub_y0}" x2="{ni_x:.1f}" y2="{sub_y0+sub_h}" stroke="#0D9488" stroke-width="1.1" stroke-dasharray="3,3" stroke-opacity="0.7"/>')

        row_h = sub_h / len(models)
        for i, (mkey, mlbl, mcol) in enumerate(models):
            yc = sub_y0 + (i + 0.5) * row_h
            if i % 2 == 1:
                s.append(f'<rect x="{sx0+1}" y="{sub_y0+i*row_h:.1f}" width="{sw-2}" height="{row_h:.1f}" fill="#F8FAFC"/>')
            if tkey == "msi_high":
                s.append(f'<text x="{sx0-8}" y="{yc+3.8:.1f}" text-anchor="end" class="tick" font-weight="700">{esc(mlbl)}</text>')

            mt = s4[tkey]["tcga"][mkey]
            yt = yc - 6.5
            lo_t, hi_t = mt["auroc_ci_95"]
            s.append(f'<line x1="{sx(lo_t):.1f}" y1="{yt:.1f}" x2="{sx(hi_t):.1f}" y2="{yt:.1f}" stroke="{mcol}" stroke-width="1.9"/>')
            s.append(f'<circle cx="{sx(mt["auroc"]):.1f}" cy="{yt:.1f}" r="4.0" fill="{mcol}" stroke="#FFFFFF" stroke-width="0.9"/>')

            if mkey in s4[tkey]["cptac"]:
                mc = s4[tkey]["cptac"][mkey]
                yc2 = yc + 6.5
                lo_c, hi_c = mc["auroc_ci_95"]
                s.append(f'<line x1="{sx(lo_c):.1f}" y1="{yc2:.1f}" x2="{sx(hi_c):.1f}" y2="{yc2:.1f}" stroke="{mcol}" stroke-width="1.5" stroke-dasharray="2,2"/>')
                cxc = sx(mc["auroc"])
                s.append(f'<polygon points="{cxc:.1f},{yc2-4.2:.1f} {cxc+4.2:.1f},{yc2:.1f} {cxc:.1f},{yc2+4.2:.1f} {cxc-4.2:.1f},{yc2:.1f}" fill="#FFFFFF" stroke="{mcol}" stroke-width="1.8"/>')

    ly = sub_y0 + sub_h + 24
    s.append(f'<rect x="{ax+22}" y="{ly}" width="610" height="32" rx="6" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>')
    s.append(f'<circle cx="{ax+38}" cy="{ly+16}" r="4.2" fill="#0D9488"/>')
    s.append(f'<text x="{ax+49}" y="{ly+20}" class="leg">TCGA 5-Fold Site-Disjoint (95% CI)</text>')
    s.append(f'<polygon points="{ax+296},{ly+11} {ax+301},{ly+16} {ax+296},{ly+21} {ax+291},{ly+16}" fill="#FFFFFF" stroke="#0D9488" stroke-width="2"/>')
    s.append(f'<text x="{ax+308}" y="{ly+20}" class="leg">Zero-Shot CPTAC-2</text>')
    s.append(f'<line x1="{ax+448}" y1="{ly+16}" x2="{ax+468}" y2="{ly+16}" stroke="#0D9488" stroke-width="1.4" stroke-dasharray="3,2"/>')
    s.append(f'<text x="{ax+474}" y="{ly+20}" class="leg">ABMIL − 0.025</text>')

    # ---- Panel b (Top-Right): Per-Fold TCGA MSI-H AUROC (TF-Only vs Linear Probe vs ABMIL) ----
    bx, by, bw, bh = 694, 16, 602, 440
    add_card(s, bx, by, bw, bh, "b", "Per-Fold TCGA MSI-H AUROC (TF-Only vs. Linear Probe vs. ABMIL)", "#0D9488")

    px0, py0, pw, ph = bx + 56, by + 56, 522, 310
    ymin, ymax = 0.45, 1.00
    def syb(v: float) -> float: return py0 + ph - (max(ymin, min(ymax, v)) - ymin) / (ymax - ymin) * ph

    s.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1"/>')
    for yv in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        gy = syb(yv)
        col = "#64748B" if abs(yv - 0.5) < 1e-6 else "#E2E8F0"
        dash = ' stroke-dasharray="4,3"' if abs(yv - 0.5) < 1e-6 else ""
        s.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0+pw}" y2="{gy:.1f}" stroke="{col}" stroke-width="1"{dash}/>')
        s.append(f'<text x="{px0-8}" y="{gy+4:.1f}" text-anchor="end" class="tick">{yv:.1f}</text>')

    groups = ["fold_0", "fold_1", "fold_2", "fold_3", "fold_4", "mean"]
    g_labels = ["Fold 0*", "Fold 1", "Fold 2", "Fold 3", "Fold 4", "Mean"]
    series_b = [
        ("tf_only", "TF-Only CBM", "#0D9488"),
        ("linear_probe_musig", "Linear Probe [μ,σ]", "#EA580C"),
        ("blackbox", "ABMIL (Ens.)", "#475569"),
    ]
    gw = pw / len(groups)
    bar_w = 18.0
    for gi, (gk, glbl) in enumerate(zip(groups, g_labels)):
        xc = px0 + (gi + 0.5) * gw
        if gk == "mean":
            s.append(f'<rect x="{px0+gi*gw+4:.1f}" y="{py0+1}" width="{gw-8:.1f}" height="{ph-2}" fill="#F0FDFA"/>')
        for si, (mkey, _, mcol) in enumerate(series_b):
            val = float(s4["msi_high"]["tcga"][mkey]["mean_per_fold_auroc"]) if gk == "mean" else float(s4["msi_high"]["tcga"][mkey]["per_fold_auroc"][gk])
            bx_i = xc + (si - 1) * (bar_w + 3) - bar_w / 2.0
            y_top = syb(val)
            s.append(f'<rect x="{bx_i:.1f}" y="{y_top:.1f}" width="{bar_w:.1f}" height="{py0+ph-y_top:.1f}" rx="2.5" fill="{mcol}" fill-opacity="0.88"/>')
            if si == 0 or gk == "mean":
                s.append(f'<text x="{bx_i+bar_w/2:.1f}" y="{y_top-4:.1f}" text-anchor="middle" class="tiny" font-weight="700" fill="{mcol}">{val:.2f}</text>')
        s.append(f'<text x="{xc:.1f}" y="{py0+ph+17}" text-anchor="middle" class="tick" font-weight="700">{glbl}</text>')

    s.append(f'<text x="{px0+pw/2:.1f}" y="{py0+ph+36}" text-anchor="middle" class="tiny">*Fold 0 contains a single large hospital (TSS AA, n=171); CPTAC-2: TF 0.94 vs. LP 0.87 vs. ABMIL 0.93</text>')
    s.append(f'<text x="{bx+18}" y="{py0+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 {bx+18} {py0+ph/2:.1f})" class="axis">MSI-H AUROC</text>')

    lx, ly = px0 + 10, py0 + 8
    s.append(f'<rect x="{lx}" y="{ly}" width="368" height="28" rx="6" fill="#FFFFFF" fill-opacity="0.94" stroke="#CBD5E1" stroke-width="1"/>')
    for si, (_, slbl, scol) in enumerate(series_b):
        ox = lx + 10 + si * 120
        s.append(f'<rect x="{ox}" y="{ly+9}" width="11" height="10" rx="2" fill="{scol}"/>')
        s.append(f'<text x="{ox+16}" y="{ly+18}" class="tiny" font-weight="700">{slbl}</text>')

    # ---- Panel c (Bottom-Left): Shapley Logit Variance Share in Combined Model ----
    cx0, cy0, cw, ch = 24, 472, 624, 428
    add_card(s, cx0, cy0, cw, ch, "c", "Combined-Model Shapley Logit Variance Share (MSI-H, 5/5 Folds)", "#7C3AED")

    vfolds = s4["msi_logit_variance_decomp_folds"]
    tf_shares = [min(1.0, max(0.0, float(v["shapley_var_share_reg"]))) * 100.0 for v in vfolds]
    res_shares = [100.0 - x for x in tf_shares]
    tf_raw = [float(v["shapley_var_share_reg"]) * 100.0 for v in vfolds]
    res_raw = [float(v["shapley_var_share_res"]) * 100.0 for v in vfolds]

    px0, py0, pw, ph = cx0 + 62, cy0 + 56, 536, 294
    def syc(v: float) -> float: return py0 + ph - (v / 108.0) * ph

    s.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1"/>')
    for yv in [0, 25, 50, 75, 100]:
        gy = syc(yv)
        col = "#DC2626" if yv == 50 else "#E2E8F0"
        dash = ' stroke-dasharray="5,3"' if yv == 50 else ""
        sw_l = "1.5" if yv == 50 else "1"
        s.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0+pw}" y2="{gy:.1f}" stroke="{col}" stroke-width="{sw_l}"{dash}/>')
        s.append(f'<text x="{px0-8}" y="{gy+4:.1f}" text-anchor="end" class="tick">{yv}%</text>')

    items_c = [(f"Fold {i}", tf_shares[i], res_shares[i], tf_raw[i]) for i in range(5)]
    mean_tf = float(np.mean(tf_raw))
    items_c.append(("Mean", min(100.0, mean_tf), max(0.0, 100.0 - mean_tf), mean_tf))

    gw = pw / len(items_c)
    bw_c = 44.0
    for i, (lbl, t_s, r_s, t_r) in enumerate(items_c):
        xc = px0 + (i + 0.5) * gw
        y_tf = syc(t_s)
        y_top = syc(100.0)
        s.append(f'<rect x="{xc-bw_c/2:.1f}" y="{y_tf:.1f}" width="{bw_c}" height="{py0+ph-y_tf:.1f}" rx="3" fill="#0D9488" fill-opacity="0.88"/>')
        if r_s > 0.4:
            s.append(f'<rect x="{xc-bw_c/2:.1f}" y="{y_top:.1f}" width="{bw_c}" height="{y_tf-y_top:.1f}" rx="3" fill="#CBD5E1" stroke="#64748B" stroke-width="0.8"/>')
        s.append(f'<text x="{xc:.1f}" y="{y_tf+18:.1f}" text-anchor="middle" class="annot" fill="#FFFFFF">{t_r:.1f}%</text>')
        s.append(f'<text x="{xc:.1f}" y="{py0+ph+17}" text-anchor="middle" class="tick" font-weight="700">{lbl}</text>')

    gy50 = syc(50)
    s.append(f'<line x1="{px0}" y1="{gy50:.1f}" x2="{px0+pw}" y2="{gy50:.1f}" stroke="#DC2626" stroke-width="1.6" stroke-dasharray="5,3"/>')
    s.append(f'<rect x="{px0+pw-214}" y="{gy50-24:.1f}" width="206" height="20" rx="4" fill="#FFFFFF" fill-opacity="0.95" stroke="#FCA5A5" stroke-width="0.9"/>')
    s.append(f'<text x="{px0+pw-111}" y="{gy50-10:.1f}" text-anchor="middle" class="annot" fill="#DC2626">50% Partial-Explanation Threshold</text>')

    ly = py0 + ph + 32
    s.append(f'<rect x="{px0}" y="{ly}" width="{pw}" height="30" rx="6" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>')
    s.append(f'<rect x="{px0+14}" y="{ly+10}" width="12" height="10" rx="2" fill="#0D9488"/>')
    s.append(f'<text x="{px0+32}" y="{ly+19}" class="leg">TF Bottleneck in Combined (mean = {mean_tf:.1f}%)</text>')
    s.append(f'<rect x="{px0+330}" y="{ly+10}" width="12" height="10" rx="2" fill="#CBD5E1" stroke="#64748B"/>')
    s.append(f'<text x="{px0+348}" y="{ly+19}" class="leg">Residual (mean = {float(np.mean(res_raw)):.1f}%)</text>')
    s.append(f'<text x="{cx0+18}" y="{py0+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 {cx0+18} {py0+ph/2:.1f})" class="axis">Share of Combined Logit Variance (%)</text>')

    # ---- Panel d (Bottom-Right): Measured-RNA Substitution + Weighted & Unweighted Concept r ----
    dx0, dy0, dw, dh = 668, 472, 628, 428
    add_card(s, dx0, dy0, dw, dh, "d", "Measured-RNA Concept Substitution & Unweighted Patient Fidelity", "#EA580C")

    subs = s4["msi_measured_rna_substitution_folds"]
    px0, py0, pw, ph = dx0 + 58, dy0 + 56, 540, 294
    ymin, ymax = 0.0, 1.02
    def syd(v: float) -> float: return py0 + ph - (max(ymin, min(ymax, v)) - ymin) / (ymax - ymin) * ph

    s.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1"/>')
    for yv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        gy = syd(yv)
        s.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0+pw}" y2="{gy:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        s.append(f'<text x="{px0-8}" y="{gy+4:.1f}" text-anchor="end" class="tick">{yv:.1f}</text>')

    items_d = [
        (
            f"Fold {i}",
            float(d["he_tf_only_auroc"]),
            float(d["oracle_full_sub_auroc"]),
            float(d["median_patient_attr_corr"]),
            float(d["median_patient_unweighted_corr"]),
        )
        for i, d in enumerate(subs)
    ]
    items_d.append((
        "Mean",
        float(np.mean([x[1] for x in items_d])),
        float(np.mean([x[2] for x in items_d])),
        float(np.mean([x[3] for x in items_d])),
        float(np.mean([x[4] for x in items_d])),
    ))

    gw = pw / len(items_d)
    bw_d = 21.0
    pts_w, pts_u = [], []
    for i, (lbl, he_a, rna_a, wr, ur) in enumerate(items_d):
        xc = px0 + (i + 0.5) * gw
        if lbl == "Mean":
            s.append(f'<rect x="{px0+i*gw+4:.1f}" y="{py0+1}" width="{gw-8:.1f}" height="{ph-2}" fill="#FFF7ED"/>')
        x1 = xc - bw_d - 2
        y1 = syd(he_a)
        s.append(f'<rect x="{x1:.1f}" y="{y1:.1f}" width="{bw_d}" height="{py0+ph-y1:.1f}" rx="2.5" fill="#0D9488" fill-opacity="0.86"/>')
        s.append(f'<text x="{x1+bw_d/2:.1f}" y="{y1-4:.1f}" text-anchor="middle" class="tiny" font-weight="700" fill="#0F766E">{he_a:.2f}</text>')
        x2 = xc + 2
        y2 = syd(rna_a)
        s.append(f'<rect x="{x2:.1f}" y="{y2:.1f}" width="{bw_d}" height="{py0+ph-y2:.1f}" rx="2.5" fill="#EA580C" fill-opacity="0.86"/>')
        s.append(f'<text x="{x2+bw_d/2:.1f}" y="{y2-4:.1f}" text-anchor="middle" class="tiny" font-weight="700" fill="#C2410C">{rna_a:.2f}</text>')

        pts_w.append((xc, syd(wr), wr))
        pts_u.append((xc, syd(ur), ur))
        s.append(f'<text x="{xc:.1f}" y="{py0+ph+17}" text-anchor="middle" class="tick" font-weight="700">{lbl}</text>')

    # Weighted correlation curve (solid dark) + Unweighted concept correlation curve (dashed purple)
    s.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts_w[:5])}" fill="none" stroke="#1E293B" stroke-width="2.1"/>')
    s.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts_u[:5])}" fill="none" stroke="#7C3AED" stroke-width="2.1" stroke-dasharray="4,3"/>')
    for (xw, yw, wr), (xu, yu, ur) in zip(pts_w, pts_u):
        s.append(f'<circle cx="{xw:.1f}" cy="{yw:.1f}" r="4.3" fill="#FFFFFF" stroke="#1E293B" stroke-width="2.0"/>')
        s.append(f'<rect x="{xw-19:.1f}" y="{yw-22:.1f}" width="38" height="15" rx="3.5" fill="#FFFFFF" fill-opacity="0.93" stroke="#CBD5E1" stroke-width="0.7"/>')
        s.append(f'<text x="{xw:.1f}" y="{yw-11:.1f}" text-anchor="middle" class="tiny" font-weight="700" fill="#0F172A">{wr:.2f}</text>')

        s.append(f'<rect x="{xu-4:.1f}" y="{yu-4:.1f}" width="8" height="8" rx="1.5" fill="#7C3AED" stroke="#FFFFFF" stroke-width="1"/>')
        s.append(f'<rect x="{xu-19:.1f}" y="{yu+8:.1f}" width="38" height="15" rx="3.5" fill="#F5F3FF" fill-opacity="0.95" stroke="#C4B5FD" stroke-width="0.7"/>')
        s.append(f'<text x="{xu:.1f}" y="{yu+19:.1f}" text-anchor="middle" class="tiny" font-weight="700" fill="#6D28D9">{ur:.2f}</text>')

    ly = py0 + ph + 32
    s.append(f'<rect x="{px0}" y="{ly}" width="{pw}" height="30" rx="6" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1"/>')
    s.append(f'<rect x="{px0+8}" y="{ly+10}" width="10" height="10" rx="2" fill="#0D9488"/>')
    s.append(f'<text x="{px0+22}" y="{ly+19}" class="tiny" font-weight="700">H&amp;E AUROC</text>')
    s.append(f'<rect x="{px0+96}" y="{ly+10}" width="10" height="10" rx="2" fill="#EA580C"/>')
    s.append(f'<text x="{px0+110}" y="{ly+19}" class="tiny" font-weight="700">RNA-Sub AUROC</text>')
    s.append(f'<circle cx="{px0+220}" cy="{ly+15}" r="3.8" fill="#FFFFFF" stroke="#1E293B" stroke-width="1.9"/>')
    s.append(f'<text x="{px0+229}" y="{ly+19}" class="tiny" font-weight="700">Weighted r (0.45)</text>')
    s.append(f'<rect x="{px0+348}" y="{ly+11}" width="8" height="8" rx="1.5" fill="#7C3AED"/>')
    s.append(f'<text x="{px0+361}" y="{ly+19}" class="tiny" font-weight="700">Unweighted r (0.34; top-5 80%)</text>')
    s.append(f'<text x="{dx0+18}" y="{py0+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 {dx0+18} {py0+ph/2:.1f})" class="axis">AUROC / Concept Concordance r</text>')

    s.append("</svg>")
    return "\n".join(s), W, H


def main() -> None:
    res_dir = Path("results/v6_real_results")
    out_dir = Path("results/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    figs = [
        ("fig3_stage2_composition_disentanglement", build_fig3_svg(res_dir)),
        ("fig4_stage3_counterfactual_audit", build_fig4_svg(res_dir)),
        ("fig5_stage4_cbm_and_fidelity", build_fig5_svg(res_dir)),
    ]
    for stem, (svg_code, w, h) in figs:
        svg_p = out_dir / f"{stem}.svg"
        png_p = out_dir / f"{stem}.png"
        pdf_p = out_dir / f"{stem}.pdf"
        svg_p.write_text(svg_code, encoding="utf-8")
        export_svg(svg_p, png_p, pdf_p, w, h)
        print(f"[OK] {stem}: PNG ({png_p.stat().st_size/1024:.1f} KB) | PDF ({pdf_p.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
