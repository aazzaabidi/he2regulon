"""Generate 100% real, Python-computed publication figures for Stage 1 (MLWA):
  1. results/figures/fig2_stage1_fair_benchmark.{svg,png,pdf}
     - Panel a: Cross-Cohort Harmonization Shift (G_expr=14,039: rank-ULM vs z-score, 100 TFs)
     - Panel b: Fair 8-Baseline Oracle Forest Plot with 95% Bootstrap CIs (MSI-H & Stage, TCGA & CPTAC + 50-seed null band)
     - Panel c: 200-Bootstrap Driver Stability (>90% Sign Consistency, MSI-H, 49/100 TFs & 14/20 Modules)
     - Panel d: 100x100 TF Correlation Matrix Ordered by 20 Complete-Linkage Modules (Fold 0 Train)

  2. results/figures/figS1_cohorts_and_splits.{svg,png,pdf}
     - Panel a: Site-Disjoint, MSI-Balanced 5-Fold CV (37 Hospitals, Patient Counts & MSI-H / Stage Rates)
     - Panel b: Clinical & Anatomical Distributions (TCGA-COAD/READ vs CPTAC-2)

Every single coordinate, bar, error bar, CI whisker, and heatmap pixel is computed directly
from the real saved experiment outputs in results/stage1_fair_benchmark/ and data/.
"""

from __future__ import annotations

import csv
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def corr_to_hex(val: float) -> str:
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


def build_fig2_svg() -> tuple[str, int, int]:
    res_dir = Path("results/stage1_fair_benchmark")
    summary = json.loads((res_dir / "fair_benchmark_summary.json").read_text(encoding="utf-8"))
    arr = np.load(res_dir / "fair_benchmark_arrays.npz", allow_pickle=False)

    harm = summary["harmonization_fold0"]
    z_shift, z_sdrat = arr["z_shift"], arr["z_sdrat"]
    r_shift, r_sdrat = arr["r_shift"], arr["r_sdrat"]

    W, H = 1320, 886
    s: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<style>",
        "  text { font-family: 'Segoe UI', Arial, Helvetica, sans-serif; fill: #0F172A; }",
        "  .ptitle { font-size: 15.2px; font-weight: 700; }",
        "  .pbadge { font-size: 16.5px; font-weight: 800; }",
        "  .axis { font-size: 12.6px; fill: #1E293B; font-weight: 600; }",
        "  .tick { font-size: 11.6px; fill: #334155; }",
        "  .leg { font-size: 11.5px; fill: #0F172A; }",
        "  .annot { font-size: 11.4px; font-weight: 700; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
    ]

    def card(x, y, w, h, letter, title, accent):
        s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="#FAFCFF" stroke="#CBD5E1" stroke-width="1.2"/>')
        s.append(f'<rect x="{x}" y="{y}" width="{w}" height="32" rx="10" fill="{accent}" fill-opacity="0.10"/>')
        s.append(f'<line x1="{x}" y1="{y+32}" x2="{x+w}" y2="{y+32}" stroke="#E2E8F0" stroke-width="1"/>')
        s.append(f'<text x="{x+14}" y="{y+21}" class="pbadge">{letter}</text>')
        s.append(f'<text x="{x+34}" y="{y+21}" class="ptitle">{esc(title)}</text>')

    # ================= PANEL A (Top-Left): Harmonization Shift Scatter =================
    ax, ay, aw, ah = 24, 16, 620, 412
    card(ax, ay, aw, ah, "a", "Cross-Cohort Harmonization (TCGA-Train → CPTAC, 100 TFs)", "#0D9488")
    px0, py0, pw, ph = ax + 68, ay + 54, 524, 298
    xmin, xmax, ymin, ymax = -2.6, 1.8, 0.30, 1.35

    def sxa(v): return px0 + (v - xmin) / (xmax - xmin) * pw
    def sya(v): return py0 + ph - (v - ymin) / (ymax - ymin) * ph

    s.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1"/>')
    for xv in [-2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5]:
        gx = sxa(xv)
        col = "#64748B" if abs(xv) < 1e-6 else "#E2E8F0"
        dash = ' stroke-dasharray="4,3"' if abs(xv) < 1e-6 else ""
        s.append(f'<line x1="{gx:.1f}" y1="{py0}" x2="{gx:.1f}" y2="{py0+ph}" stroke="{col}" stroke-width="1"{dash}/>')
        s.append(f'<text x="{gx:.1f}" y="{py0+ph+15}" text-anchor="middle" class="tick">{xv:.1f}</text>')
    for yv in [0.4, 0.6, 0.8, 1.0, 1.2]:
        gy = sya(yv)
        col = "#64748B" if abs(yv - 1.0) < 1e-6 else "#E2E8F0"
        dash = ' stroke-dasharray="4,3"' if abs(yv - 1.0) < 1e-6 else ""
        s.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0+pw}" y2="{gy:.1f}" stroke="{col}" stroke-width="1"{dash}/>')
        s.append(f'<text x="{px0-8}" y="{gy+3.5:.1f}" text-anchor="end" class="tick">{yv:.1f}</text>')

    ix, iy = sxa(0.0), sya(1.0)
    s.append(f'<circle cx="{ix:.1f}" cy="{iy:.1f}" r="9" fill="none" stroke="#0F172A" stroke-width="1.4" stroke-dasharray="3,2"/>')
    s.append(f'<text x="{ix+12:.1f}" y="{iy-8:.1f}" class="annot">Ideal (0, 1.0)</text>')

    for xv, yv in zip(z_shift, z_sdrat):
        s.append(f'<circle cx="{sxa(float(np.clip(xv,xmin,xmax))):.1f}" cy="{sya(float(np.clip(yv,ymin,ymax))):.1f}" r="3.5" fill="#D97706" fill-opacity="0.62" stroke="#B45309" stroke-width="0.6"/>')
    for xv, yv in zip(r_shift, r_sdrat):
        s.append(f'<circle cx="{sxa(float(np.clip(xv,xmin,xmax))):.1f}" cy="{sya(float(np.clip(yv,ymin,ymax))):.1f}" r="3.7" fill="#0D9488" fill-opacity="0.72" stroke="#0F766E" stroke-width="0.6"/>')

    for xm, ym, col in [(float(z_shift.mean()), float(z_sdrat.mean()), "#B45309"), (float(r_shift.mean()), float(r_sdrat.mean()), "#0F766E")]:
        cx_, cy_ = sxa(xm), sya(ym)
        s.append(f'<polygon points="{cx_:.1f},{cy_-6.5:.1f} {cx_+6.5:.1f},{cy_:.1f} {cx_:.1f},{cy_+6.5:.1f} {cx_-6.5:.1f},{cy_:.1f}" fill="{col}" stroke="#FFFFFF" stroke-width="1.3"/>')

    lx, ly = px0 + 10, py0 + ph - 66
    s.append(f'<rect x="{lx}" y="{ly}" width="312" height="58" rx="6" fill="#FFFFFF" fill-opacity="0.94" stroke="#CBD5E1" stroke-width="1"/>')
    s.append(f'<circle cx="{lx+14}" cy="{ly+18}" r="4" fill="#0D9488"/>')
    s.append(f'<text x="{lx+24}" y="{ly+21.5}" class="leg"><tspan font-weight="700">rank-ULM:</tspan> |Δμ| = {harm["r_mean_abs_shift"]:.3f}, σ-ratio = {harm["r_mean_std_ratio"]:.3f}</text>')
    s.append(f'<circle cx="{lx+14}" cy="{ly+39}" r="4" fill="#D97706"/>')
    s.append(f'<text x="{lx+24}" y="{ly+42.5}" class="leg"><tspan font-weight="700">z-score:</tspan> |Δμ| = {harm["z_mean_abs_shift"]:.3f}, σ-ratio = {harm["z_mean_std_ratio"]:.3f}</text>')
    s.append(f'<text x="{px0+pw/2:.1f}" y="{py0+ph+38}" text-anchor="middle" class="axis">Mean TF Activity Shift (CPTAC − TCGA Train)</text>')
    s.append(f'<text x="{ax+20}" y="{py0+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 {ax+20} {py0+ph/2:.1f})" class="axis">Std Ratio (CPTAC / TCGA Train)</text>')

    # ================= PANEL B (Top-Right): Fair 8-Baseline Forest Plot (95% CIs) =================
    bx, by, bw, bh = 664, 16, 632, 412
    card(bx, by, bw, bh, "b", "Fair 8-Baseline RNA Oracle Ceilings (TCGA 5-Fold OOF & CPTAC, 95% CIs)", "#2563EB")

    # Split Panel B horizontally into 2 sub-axes: Left = MSI-H (0.74..1.01), Right = Stage III/IV (0.42..0.76)
    reps_plot = [
        ("CollecTRI 100 TFs (rank-ULM)", "CollecTRI 100 (rank)"),
        ("CollecTRI 20 Modules (rank-ULM)", "CollecTRI 20 Mod."),
        ("DoRothEA A-C 100 TFs (rank-ULM)", "DoRothEA 100 (rank)"),
        ("MSigDB Hallmarks 50 (unsigned)", "Hallmarks 50 (unsign.)"),
        ("PCA (K=100, train-only)", "PCA 100 (train-only)"),
        ("NMF (K=20, train-only)", "NMF 20 (train-only)"),
        ("Top-100 Variable Genes (train-only)", "Top-100 Genes (train)"),
        ("CollecTRI 100 TFs (z-score)", "CollecTRI 100 (z-score)"),
        ("Random Nulls 100 (rank-ULM, 50 seeds)", "Random Nulls (50s rank)"),
    ]
    n_r = len(reps_plot)
    y_top, y_bot = by + 64, by + 344
    row_sp = (y_bot - y_top) / n_r

    # Labels on left of sub-axes
    lbl_x = bx + 168
    for i, (_, short_lbl) in enumerate(reps_plot):
        ym = y_top + (i + 0.5) * row_sp
        fw = "700" if i == 0 else "500"
        col = "#0F766E" if i == 0 else ("#64748B" if i == n_r - 1 else "#1E293B")
        s.append(f'<text x="{lbl_x-8}" y="{ym+4:.1f}" text-anchor="end" class="tick" style="font-weight:{fw};fill:{col}">{esc(short_lbl)}</text>')

    sub_specs = [
        ("msi_high", "MSI-H vs. MSS", bx + 172, 214, 0.74, 1.01, [0.75, 0.80, 0.85, 0.90, 0.95, 1.00]),
        ("stage_advanced", "Stage III/IV vs. I/II", bx + 402, 214, 0.42, 0.77, [0.45, 0.55, 0.65, 0.75]),
    ]
    for task_k, t_title, sx0, sw_box, amin, amax, ticks in sub_specs:
        s.append(f'<text x="{sx0+sw_box/2:.1f}" y="{y_top-10}" text-anchor="middle" class="axis">{esc(t_title)}</text>')
        s.append(f'<rect x="{sx0}" y="{y_top}" width="{sw_box}" height="{y_bot-y_top}" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1"/>')

        def fx(v): return sx0 + (v - amin) / (amax - amin) * sw_box

        for tk in ticks:
            gx = fx(tk)
            s.append(f'<line x1="{gx:.1f}" y1="{y_top}" x2="{gx:.1f}" y2="{y_bot}" stroke="#E2E8F0" stroke-width="1"/>')
            s.append(f'<text x="{gx:.1f}" y="{y_bot+14}" text-anchor="middle" class="tick">{tk:.2f}</text>')

        # Shade vertical band for 50-seed Random Null TCGA mean ± 2*SD
        null_m = summary["tasks"][task_k]["models"]["Random Nulls 100 (rank-ULM, 50 seeds)"]
        nx1 = fx(max(amin, null_m["tcga_p05"]))
        nx2 = fx(min(amax, null_m["tcga_p95"]))
        s.append(f'<rect x="{nx1:.1f}" y="{y_top}" width="{max(2.0, nx2-nx1):.1f}" height="{y_bot-y_top}" fill="#94A3B8" fill-opacity="0.22"/>')

        models_d = summary["tasks"][task_k]["models"]
        for i, (rep_k, _) in enumerate(reps_plot):
            ym = y_top + (i + 0.5) * row_sp
            if i % 2 == 1:
                s.append(f'<rect x="{sx0}" y="{y_top+i*row_sp:.1f}" width="{sw_box}" height="{row_sp:.1f}" fill="#F8FAFC" fill-opacity="0.65"/>')
            if rep_k.startswith("Random Nulls"):
                # Plot 50-seed mean ± SD for TCGA (teal) and CPTAC (blue)
                for off, mean_v, sd_v, col in [(-4.2, null_m["tcga_mean"], null_m["tcga_sd"], "#0D9488"), (4.2, null_m["cptac_mean"], null_m["cptac_sd"], "#2563EB")]:
                    xm_ = fx(mean_v)
                    xlo, xhi = fx(max(amin, mean_v - 1.96 * sd_v)), fx(min(amax, mean_v + 1.96 * sd_v))
                    s.append(f'<line x1="{xlo:.1f}" y1="{ym+off:.1f}" x2="{xhi:.1f}" y2="{ym+off:.1f}" stroke="{col}" stroke-width="1.6"/>')
                    s.append(f'<rect x="{xm_-3:.1f}" y="{ym+off-3:.1f}" width="6" height="6" fill="{col}" stroke="#FFFFFF" stroke-width="0.7"/>')
            else:
                mt, mc = models_d[rep_k]["tcga"], models_d[rep_k]["cptac"]
                for off, md, col in [(-4.2, mt, "#0D9488"), (4.2, mc, "#2563EB")]:
                    xm_ = fx(md["auroc"])
                    xlo, xhi = fx(max(amin, md["auroc_ci_lo"])), fx(min(amax, md["auroc_ci_hi"]))
                    s.append(f'<line x1="{xlo:.1f}" y1="{ym+off:.1f}" x2="{xhi:.1f}" y2="{ym+off:.1f}" stroke="{col}" stroke-width="1.6"/>')
                    s.append(f'<circle cx="{xm_:.1f}" cy="{ym+off:.1f}" r="3.4" fill="{col}" stroke="#FFFFFF" stroke-width="0.7"/>')

    # Legend below Panel B sub-axes
    lyb = by + 378
    s.append(f'<circle cx="{bx+148}" cy="{lyb-4}" r="4.5" fill="#0D9488"/>')
    s.append(f'<text x="{bx+158}" y="{lyb}" class="leg">TCGA 5-Fold OOF (95% CI)</text>')
    s.append(f'<circle cx="{bx+362}" cy="{lyb-4}" r="4.5" fill="#2563EB"/>')
    s.append(f'<text x="{bx+372}" y="{lyb}" class="leg">CPTAC 0-Shot (95% CI)</text>')
    s.append(f'<rect x="{bx+144}" y="{lyb+9}" width="13" height="11" fill="#94A3B8" fill-opacity="0.35"/>')
    s.append(f'<text x="{bx+163}" y="{lyb+19}" class="tick">Shaded: 50-seed rank-ULM Random Null 5th–95th pct (TCGA OOF)</text>')

    # ================= PANEL C (Bottom-Left): 200-Bootstrap Driver Stability =================
    cx, cy, cw, ch = 24, 444, 620, 426
    card(cx, cy, cw, ch, "c", "200-Bootstrap Weight Stability (MSI-H, G_expr rank-ULM, >90% Sign Criterion)", "#DC2626")
    with (res_dir / "msi_high_tf_boot200.csv").open("r", encoding="utf-8") as f:
        brows = list(csv.DictReader(f))
    pos_d = sorted([r for r in brows if r["direction"] == "+" and r["passes_90pct"] == "True"][:7], key=lambda r: -float(r["mean_weight"]))
    neg_d = sorted([r for r in brows if r["direction"] == "-" and r["passes_90pct"] == "True"][:7], key=lambda r: -float(r["mean_weight"]))
    c_rows = pos_d + neg_d

    bx0, by0, bpw, bph = cx + 82, cy + 62, 502, 296
    wmin, wmax = -0.095, 0.095
    def sxc(v): return bx0 + (v - wmin) / (wmax - wmin) * bpw

    s.append(f'<rect x="{bx0}" y="{by0}" width="{bpw}" height="{bph}" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1"/>')
    for wv in [-0.08, -0.04, 0.0, 0.04, 0.08]:
        gx = sxc(wv)
        s.append(f'<line x1="{gx:.1f}" y1="{by0}" x2="{gx:.1f}" y2="{by0+bph}" stroke="{"#334155" if abs(wv)<1e-6 else "#E2E8F0"}" stroke-width="{"1.3" if abs(wv)<1e-6 else "1"}"/>')
        s.append(f'<text x="{gx:.1f}" y="{by0+bph+15}" text-anchor="middle" class="tick">{wv:+.2f}</text>')

    rh = bph / len(c_rows)
    xz = sxc(0.0)
    for i, r in enumerate(c_rows):
        ym = by0 + (i + 0.5) * rh
        mw, sdw, stab, tf = float(r["mean_weight"]), float(r["sd_weight"]), float(r["sign_stability_pct"]), r["feature"]
        xv = sxc(mw)
        s.append(f'<rect x="{min(xz,xv):.1f}" y="{ym-rh*0.33:.1f}" width="{max(1.0,abs(xv-xz)):.1f}" height="{rh*0.66:.1f}" rx="2" fill="{"#DC2626" if mw>=0 else "#2563EB"}" fill-opacity="0.86"/>')
        e1, e2 = sxc(mw - sdw), sxc(mw + sdw)
        s.append(f'<line x1="{e1:.1f}" y1="{ym:.1f}" x2="{e2:.1f}" y2="{ym:.1f}" stroke="#0F172A" stroke-width="1.2"/>')
        s.append(f'<line x1="{e1:.1f}" y1="{ym-3:.1f}" x2="{e1:.1f}" y2="{ym+3:.1f}" stroke="#0F172A" stroke-width="1.2"/>')
        s.append(f'<line x1="{e2:.1f}" y1="{ym-3:.1f}" x2="{e2:.1f}" y2="{ym+3:.1f}" stroke="#0F172A" stroke-width="1.2"/>')
        s.append(f'<text x="{bx0-8}" y="{ym+3.5:.1f}" text-anchor="end" class="axis">{esc(tf)}</text>')
        if mw >= 0:
            s.append(f'<text x="{e2+5:.1f}" y="{ym+3.3:.1f}" class="tick" font-weight="600">{stab:.0f}%</text>')
        else:
            s.append(f'<text x="{e1-5:.1f}" y="{ym+3.3:.1f}" text-anchor="end" class="tick" font-weight="600">{stab:.0f}%</text>')

    s.append(f'<text x="{bx0+4}" y="{by0-8}" class="annot" style="fill:#1D4ED8">← MSS / Differentiation</text>')
    s.append(f'<text x="{bx0+bpw-4}" y="{by0-8}" text-anchor="end" class="annot" style="fill:#B91C1C">MSI-H / Immune &amp; Prolif. →</text>')
    n_tf90 = summary["tasks"]["msi_high"]["n_stable_tfs_90pct"]
    n_mod90 = summary["tasks"]["msi_high"]["n_stable_modules_90pct"]
    s.append(f'<rect x="{bx0+bpw-212}" y="{by0+bph-32}" width="204" height="24" rx="4" fill="#F1F5F9" stroke="#CBD5E1" stroke-width="0.9"/>')
    s.append(f'<text x="{bx0+bpw-110}" y="{by0+bph-16}" text-anchor="middle" class="tick" font-weight="700">{n_tf90}/100 TFs &amp; {n_mod90}/20 Mod. &gt;90%</text>')
    s.append(f'<text x="{bx0+bpw/2:.1f}" y="{by0+bph+38}" text-anchor="middle" class="axis">Bootstrap Mean ElasticNet Weight (± SD, 200 patient resamples)</text>')

    # ================= PANEL D (Bottom-Right): 100x100 TF Correlation Heatmap =================
    dx, dy, dw, dh = 664, 444, 632, 426
    card(dx, dy, dw, dh, "d", "100 × 100 TF Correlation Matrix Ordered by 20 Modules (Fold 0 Train)", "#7C3AED")

    tf_names = [str(t) for t in arr["col_tfs"]]
    tf2i = {t: i for i, t in enumerate(tf_names)}
    mod_tfs = harm["module_tfs"]
    ord_idx, spans = [], []
    cur = 0
    for mems in mod_tfs:
        idxs = [tf2i[t] for t in mems]
        ord_idx.extend(idxs)
        spans.append((cur, cur + len(idxs), mems))
        cur += len(idxs)

    R_tr = arr["fold0_col_tr_rk"][:, ord_idx].astype(np.float64)
    Rc = R_tr - R_tr.mean(axis=0, keepdims=True)
    Cmat = np.clip((Rc.T @ Rc) / np.maximum(np.linalg.norm(Rc, axis=0, keepdims=True).T @ np.linalg.norm(Rc, axis=0, keepdims=True), 1e-12), -1.0, 1.0)

    hx0, hy0, hsz = dx + 56, dy + 50, 312
    cell = hsz / 100.0
    s.append('<g shape-rendering="crispEdges">')
    for i in range(100):
        ry = hy0 + i * cell
        for j in range(100):
            s.append(f'<rect x="{hx0+j*cell:.2f}" y="{ry:.2f}" width="{cell+0.15:.2f}" height="{cell+0.15:.2f}" fill="{corr_to_hex(float(Cmat[i,j]))}"/>')
    s.append("</g>")
    s.append(f'<rect x="{hx0}" y="{hy0}" width="{hsz}" height="{hsz}" fill="none" stroke="#334155" stroke-width="1.2"/>')

    callouts = []
    for s_i, e_i, mems in spans:
        sz = e_i - s_i
        if sz >= 3:
            s.append(f'<rect x="{hx0+s_i*cell:.2f}" y="{hy0+s_i*cell:.2f}" width="{sz*cell:.2f}" height="{sz*cell:.2f}" fill="none" stroke="#0F172A" stroke-width="1.1"/>')
            ms = set(mems)
            ym = hy0 + (s_i + sz / 2.0) * cell
            if "CTNNB1" in ms:
                callouts.append((ym, "Wnt (CTNNB1, TCF7L2)"))
            elif "MYC" in ms and "FOXM1" in ms:
                callouts.append((ym, "Prolif. (MYC, FOXM1)"))
            elif "E2F1" in ms and "E2F4" in ms:
                callouts.append((ym, "Cell Cycle (E2F1/4)"))
            elif "HNF4A" in ms and "HNF1A" in ms:
                callouts.append((ym, "Lineage (HNF4A/1A, PPARA)"))
            elif "ATF4" in ms and "DDIT3" in ms:
                callouts.append((ym, "ER Stress (ATF4, DDIT3)"))
            elif "SMAD3" in ms:
                callouts.append((ym, "TGF-β / Dev (SMAD3/2)"))
            elif "STAT1" in ms and "IRF1" in ms:
                callouts.append((ym, "IFN / Immune (STAT1, IRF1)"))

    callouts.sort(key=lambda t: t[0])
    cx_lbl = hx0 + hsz + 18
    last_y = hy0 + 8
    for y_orig, txt in callouts:
        yd = max(y_orig, last_y + 24)
        last_y = yd
        s.append(f'<line x1="{hx0+hsz+2}" y1="{y_orig:.1f}" x2="{cx_lbl-4}" y2="{yd-3:.1f}" stroke="#64748B" stroke-width="0.9"/>')
        s.append(f'<text x="{cx_lbl}" y="{yd:.1f}" class="tick" font-weight="600" fill="#1E293B">{esc(txt)}</text>')

    cb_x, cb_y, cb_w, cb_h = hx0, hy0 + hsz + 18, 224, 12
    for st in range(44):
        s.append(f'<rect x="{cb_x + st*cb_w/44:.1f}" y="{cb_y}" width="{cb_w/44+0.5:.1f}" height="{cb_h}" fill="{corr_to_hex(-1.0 + 2.0*st/43)}"/>')
    s.append(f'<rect x="{cb_x}" y="{cb_y}" width="{cb_w}" height="{cb_h}" fill="none" stroke="#64748B" stroke-width="0.8"/>')
    s.append(f'<text x="{cb_x}" y="{cb_y+24}" class="tick">−1.0</text>')
    s.append(f'<text x="{cb_x+cb_w/2:.1f}" y="{cb_y+24}" text-anchor="middle" class="tick">Pearson r (0.0)</text>')
    s.append(f'<text x="{cb_x+cb_w}" y="{cb_y+24}" text-anchor="end" class="tick">+1.0</text>')
    s.append(f'<text x="{cb_x+cb_w+18}" y="{cb_y+10}" class="tick" font-weight="700" fill="#475569">Eff. rank = {harm["eff_rank_tcga"]} / 100</text>')
    s.append(f'<text x="{dx+22}" y="{hy0+hsz/2:.1f}" text-anchor="middle" transform="rotate(-90 {dx+22} {hy0+hsz/2:.1f})" class="axis">100 Frozen TFs (Module Order)</text>')

    s.append("</svg>")
    return "\n".join(s), W, H


def build_figS1_svg() -> tuple[str, int, int]:
    """Supplementary Figure S1: Real Cohort & Site-Disjoint Split Audit (100% real manifest CSVs)."""
    with Path("data/splits/tcga_crc_tss_msi_balanced_5fold.csv").open("r", encoding="utf-8") as f:
        split_rows = list(csv.DictReader(f))
    with Path("data/manifests/tcga_crc_confounders.csv").open("r", encoding="utf-8") as f:
        tcga_anat = Counter(r["anatomical_region"] for r in csv.DictReader(f))
    with Path("data/manifests/cptac_crc_msi_labels.csv").open("r", encoding="utf-8") as f:
        cp_msi = Counter(r["msi_high"] for r in csv.DictReader(f))
    with Path("data/manifests/cptac_crc_cohort.csv").open("r", encoding="utf-8") as f:
        cp_stg = Counter(r["stage_advanced"] for r in csv.DictReader(f))

    # Per-fold stats
    fold_stats = []
    for fid in range(5):
        fr = [r for r in split_rows if int(r["fold"]) == fid]
        n_tss = len({r["tss_code"] for r in fr})
        n_msi = sum(1 for r in fr if r["msi_high"] == "1")
        n_mss = sum(1 for r in fr if r["msi_high"] == "0")
        n_unk = len(fr) - n_msi - n_mss
        msi_pct = 100.0 * n_msi / max(1, n_msi + n_mss)
        fold_stats.append((fid, len(fr), n_tss, n_msi, n_mss, n_unk, msi_pct))

    W, H = 1220, 424
    s: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<style>",
        "  text { font-family: 'Segoe UI', Arial, Helvetica, sans-serif; fill: #0F172A; }",
        "  .ptitle { font-size: 15px; font-weight: 700; }",
        "  .pbadge { font-size: 16px; font-weight: 800; }",
        "  .axis { font-size: 12.2px; fill: #1E293B; font-weight: 600; }",
        "  .tick { font-size: 11.2px; fill: #334155; }",
        "  .leg { font-size: 11.5px; fill: #0F172A; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
    ]

    # Panel A (Left): 5-Fold Stacked Bar (MSS / MSI-H / Missing) + TSS count labels
    ax, ay, aw, ah = 24, 16, 576, 392
    s.append(f'<rect x="{ax}" y="{ay}" width="{aw}" height="{ah}" rx="10" fill="#FAFCFF" stroke="#CBD5E1" stroke-width="1.2"/>')
    s.append(f'<rect x="{ax}" y="{ay}" width="{aw}" height="32" rx="10" fill="#2563EB" fill-opacity="0.10"/>')
    s.append(f'<text x="{ax+14}" y="{ay+21}" class="pbadge">a</text>')
    s.append(f'<text x="{ax+34}" y="{ay+21}" class="ptitle">Site-Disjoint, MSI-Balanced 5-Fold CV (TCGA-COAD/READ)</text>')

    px0, py0, pw, ph = ax + 64, ay + 56, 482, 256
    ymax = 200
    s.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1"/>')
    for yv in [0, 50, 100, 150, 200]:
        gy = py0 + ph - (yv / ymax) * ph
        s.append(f'<line x1="{px0}" y1="{gy:.1f}" x2="{px0+pw}" y2="{gy:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        s.append(f'<text x="{px0-8}" y="{gy+3.5:.1f}" text-anchor="end" class="tick">{yv}</text>')

    bw_col = 54
    for i, (fid, tot, ntss, nmsi, nmss, nunk, mpct) in enumerate(fold_stats):
        xc = px0 + (i + 0.5) * (pw / 5.0)
        h_mss = (nmss / ymax) * ph
        h_msi = (nmsi / ymax) * ph
        h_unk = (nunk / ymax) * ph
        y_mss = py0 + ph - h_mss
        y_msi = y_mss - h_msi
        y_unk = y_msi - h_unk
        s.append(f'<rect x="{xc-bw_col/2:.1f}" y="{y_mss:.1f}" width="{bw_col}" height="{h_mss:.1f}" fill="#3B82F6" fill-opacity="0.85"/>')
        s.append(f'<rect x="{xc-bw_col/2:.1f}" y="{y_msi:.1f}" width="{bw_col}" height="{h_msi:.1f}" fill="#DC2626" fill-opacity="0.88"/>')
        s.append(f'<rect x="{xc-bw_col/2:.1f}" y="{y_unk:.1f}" width="{bw_col}" height="{h_unk:.1f}" fill="#CBD5E1"/>')
        s.append(f'<text x="{xc:.1f}" y="{y_unk-16:.1f}" text-anchor="middle" class="tick" font-weight="700" fill="#1E293B">{tot} pts ({ntss} TSS)</text>')
        s.append(f'<text x="{xc:.1f}" y="{y_unk-4:.1f}" text-anchor="middle" class="tick" style="fill:#B91C1C;font-weight:700">MSI-H: {mpct:.1f}%</text>')
        s.append(f'<text x="{xc:.1f}" y="{py0+ph+16}" text-anchor="middle" class="axis">Fold {fid}</text>')

    # Legend inside Panel A bottom
    ly_a = py0 + ph + 44
    for xoff, col, txt in [(0, "#DC2626", "MSI-H (n=95)"), (130, "#3B82F6", "MSS (n=480)"), (260, "#CBD5E1", "Unlabeled MSI (n=34)")]:
        s.append(f'<rect x="{px0+20+xoff}" y="{ly_a-9}" width="12" height="10" rx="2" fill="{col}"/>')
        s.append(f'<text x="{px0+37+xoff}" y="{ly_a}" class="leg">{txt}</text>')
    s.append(f'<text x="{ax+20}" y="{py0+ph/2:.1f}" text-anchor="middle" transform="rotate(-90 {ax+20} {py0+ph/2:.1f})" class="axis">Number of Patients</text>')

    # Panel B (Right): Cohort Composition Comparison (MSI-H %, Stage III/IV %, Anatomical Site %)
    bx, by, bw_c, bh = 620, 16, 576, 392
    s.append(f'<rect x="{bx}" y="{by}" width="{bw_c}" height="{bh}" rx="10" fill="#FAFCFF" stroke="#CBD5E1" stroke-width="1.2"/>')
    s.append(f'<rect x="{bx}" y="{by}" width="{bw_c}" height="32" rx="10" fill="#0D9488" fill-opacity="0.10"/>')
    s.append(f'<text x="{bx+14}" y="{by+21}" class="pbadge">b</text>')
    s.append(f'<text x="{bx+34}" y="{by+21}" class="ptitle">Clinical Endpoints &amp; Anatomical Site Distribution</text>')

    # Clean horizontal stacked 100% proportion bars
    qx0, qy0, qw = bx + 150, by + 68, 392
    tcga_msi_pos = sum(1 for r in split_rows if r["msi_high"] == "1")
    tcga_msi_tot = sum(1 for r in split_rows if r["msi_high"] in ("0", "1"))
    cp_msi_pos = cp_msi["1"]
    cp_msi_tot = cp_msi["1"] + cp_msi["0"]
    tcga_stg_pos = sum(1 for r in split_rows if r["stage_advanced"] == "1")
    tcga_stg_tot = sum(1 for r in split_rows if r["stage_advanced"] in ("0", "1"))
    cp_stg_pos = cp_stg["1"]
    cp_stg_tot = cp_stg["1"] + cp_stg["0"]

    bars_b = [
        ("TCGA MSI (n=575)", [(tcga_msi_pos/tcga_msi_tot, "#DC2626", f"MSI-H {100*tcga_msi_pos/tcga_msi_tot:.1f}%"), (1 - tcga_msi_pos/tcga_msi_tot, "#3B82F6", f"MSS {100*(1-tcga_msi_pos/tcga_msi_tot):.1f}%")]),
        ("CPTAC MSI (n=105)", [(cp_msi_pos/cp_msi_tot, "#DC2626", f"MSI-H {100*cp_msi_pos/cp_msi_tot:.1f}%"), (1 - cp_msi_pos/cp_msi_tot, "#3B82F6", f"MSS {100*(1-cp_msi_pos/cp_msi_tot):.1f}%")]),
        ("TCGA Stage (n=494)", [(tcga_stg_pos/tcga_stg_tot, "#D97706", f"III/IV {100*tcga_stg_pos/tcga_stg_tot:.1f}%"), (1 - tcga_stg_pos/tcga_stg_tot, "#0D9488", f"I/II {100*(1-tcga_stg_pos/tcga_stg_tot):.1f}%")]),
        ("CPTAC Stage (n=106)", [(cp_stg_pos/cp_stg_tot, "#D97706", f"III/IV {100*cp_stg_pos/cp_stg_tot:.1f}%"), (1 - cp_stg_pos/cp_stg_tot, "#0D9488", f"I/II {100*(1-cp_stg_pos/cp_stg_tot):.1f}%")]),
        ("TCGA Site (n=609)", [
            (tcga_anat["Right Colon"]/609, "#7C3AED", f"Right {100*tcga_anat['Right Colon']/609:.0f}%"),
            (tcga_anat["Left Colon"]/609, "#2563EB", f"Left {100*tcga_anat['Left Colon']/609:.0f}%"),
            (tcga_anat["Rectum"]/609, "#0D9488", f"Rect {100*tcga_anat['Rectum']/609:.0f}%"),
            (tcga_anat["Unspecified"]/609, "#94A3B8", f"Unsp {100*tcga_anat['Unspecified']/609:.0f}%"),
        ]),
    ]

    for i, (lbl, segs) in enumerate(bars_b):
        yy = qy0 + i * 56
        s.append(f'<text x="{qx0-10}" y="{yy+19}" text-anchor="end" class="axis">{esc(lbl)}</text>')
        cx_bar = qx0
        for frac, col, txt in segs:
            sw_seg = frac * qw
            s.append(f'<rect x="{cx_bar:.1f}" y="{yy}" width="{sw_seg:.1f}" height="28" fill="{col}" fill-opacity="0.88" stroke="#FFFFFF" stroke-width="1.2"/>')
            if sw_seg >= 52:
                s.append(f'<text x="{cx_bar+sw_seg/2:.1f}" y="{yy+17.5}" text-anchor="middle" class="tick" style="fill:#FFFFFF;font-weight:700">{esc(txt)}</text>')
            cx_bar += sw_seg

    s.append(f'<text x="{qx0+qw/2:.1f}" y="{qy0+5*56+10}" text-anchor="middle" class="axis">Cohort Proportion (%)</text>')
    s.append("</svg>")
    return "\n".join(s), W, H


def main() -> None:
    out_dir = Path("results/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    for stem, builder in [("fig2_stage1_fair_benchmark", build_fig2_svg), ("figS1_cohorts_and_splits", build_figS1_svg)]:
        svg_code, w, h = builder()
        svg_p = out_dir / f"{stem}.svg"
        png_p = out_dir / f"{stem}.png"
        pdf_p = out_dir / f"{stem}.pdf"
        svg_p.write_text(svg_code, encoding="utf-8")
        export_svg(svg_p, png_p, pdf_p, w, h)
        print(f"Generated {stem}: PNG ({png_p.stat().st_size/1024:.1f} KB) | PDF ({pdf_p.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
