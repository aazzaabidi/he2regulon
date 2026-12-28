#!/usr/bin/env python3
"""Generate ALL 6 publication-grade vector figures (SVG, native vector PDF, 2x PNG)
directly from pure CCLE CoRegNet-COAD v7 results in results/coregnet_ccle_v7_results/.

Figures produced in results/figures/:
  1. fig1_method_architecture.{svg,pdf,png}            (3-stage pure CoRegNet-COAD architecture, +25% font sizes!)
  2. figS1_cohorts_and_splits.{svg,pdf,png}            (TCGA 37-TSS 5-fold splits + all 6 endpoints prevalence)
  3. fig2_stage1_fair_benchmark.{svg,pdf,png}          (Stage 1 harmonization, 6-endpoint oracle, bootstrap, 20-module corr)
  4. fig3_stage2_composition_disentanglement.{svg,pdf,png} (Stage 2 top-15 by r_partial, scatter+controls, within-subtype, CPTAC-2)
  5. fig4_stage3_cbm_and_fidelity.{svg,pdf,png}        (Stage 3 6-endpoint AUROC, complete logit drift, Shapley, RNA sub)
  6. graphical_abstract_mlwa.{svg,pdf,png}             (Elsevier MLWA 5:2 graphical abstract, 100% CoRegNet-COAD)
"""

from __future__ import annotations

import ast
import csv
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V7_DIR = ROOT / "results/coregnet_ccle_v7_results"
FIG_DIR = ROOT / "results/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def corr_to_hex(val: float) -> str:
    v = max(-1.0, min(1.0, float(val)))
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


def export_svg(svg_text: str, stem: str, w: int, h: int) -> None:
    svg_path = FIG_DIR / f"{stem}.svg"
    png_path = FIG_DIR / f"{stem}.png"
    pdf_path = FIG_DIR / f"{stem}.pdf"
    svg_path.write_text(svg_text, encoding="utf-8")

    chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    if not chrome.exists():
        chrome = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

    html_path = svg_path.with_suffix(".html")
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
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            str(chrome), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path.resolve()}", file_url,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    html_path.unlink(missing_ok=True)
    print(f"  [OK] {stem}.{{svg,pdf,png}} ({w}x{h})")


# ==============================================================================
# FIGURE 1: 3-STAGE PURE CoRegNet-COAD (CCLE) ARCHITECTURE (+25% LARGER FONTS!)
# ==============================================================================
def make_fig1(d: dict) -> tuple[str, int, int]:
    W, H = 1520, 820
    s = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<defs>",
        '  <marker id="arr-s" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#334155"/></marker>',
        '  <marker id="arr-p" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#7C3AED"/></marker>',
        '  <marker id="arr-t" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#0D9488"/></marker>',
        '  <marker id="arr-n" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#1E3A8A"/></marker>',
        '  <filter id="sh" x="-4%" y="-4%" width="108%" height="112%"><feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0F172A" flood-opacity="0.08"/></filter>',
        "</defs>",
        "<style>",
        "  text { font-family: 'Segoe UI', Arial, Helvetica, sans-serif; fill: #0F172A; }",
        "  .stghdr { font-size: 20px; font-weight: 800; }",
        "  .cardt  { font-size: 16px; font-weight: 700; fill: #0F172A; }",
        "  .cards  { font-size: 14px; fill: #334155; }",
        "  .badge  { font-size: 14px; font-weight: 700; }",
        "  .foot   { font-size: 15px; font-weight: 700; fill: #0F766E; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
    ]

    def box(x, y, w, h, fill="#FFFFFF", stroke="#94A3B8", sw=1.8, rx=12, sh=False):
        flt = ' filter="url(#sh)"' if sh else ""
        s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{flt}/>')

    def txt(cx, y, lines, cls="cardt", dy=20, anchor="middle", color=None):
        st = f' style="fill:{color}"' if color else ""
        for i, ln in enumerate(lines):
            s.append(f'<text x="{cx}" y="{y + i*dy}" text-anchor="{anchor}" class="{cls}"{st}>{esc(ln)}</text>')

    # ---------- STAGE 1A (Top-Left): Privileged CoRegNet-COAD Targets ----------
    box(24, 22, 650, 232, fill="#FAF5FF", stroke="#8B5CF6", sw=2.0, rx=14, sh=True)
    txt(44, 52, ["Stage 1A: Privileged CoRegNet-COAD Targets (Train Only)"], cls="stghdr", anchor="start", color="#5B21B6")

    box(42, 72, 186, 162, fill="#FFFFFF", stroke="#C4B5FD", sw=1.5, rx=10)
    txt(135, 102, ["Bulk RNA-seq", "(TCGA, N = 609)"], cls="cardt", dy=21)
    txt(135, 152, ["log2(TPM+1)", "Train-only G_expr", "(14,042 genes)"], cls="cards", dy=19)

    txt(244, 156, ["+"], cls="stghdr", color="#6D28D9")

    box(260, 72, 198, 162, fill="#FFFFFF", stroke="#C4B5FD", sw=1.5, rx=10)
    txt(359, 102, ["CoRegNet-COAD", "(74 CCLE Lines)"], cls="cardt", dy=21, color="#5B21B6")
    txt(359, 150, ["25,496 signed edges", "52.1% +1 / 47.9% −1", "0 TCGA/CPTAC overlap"], cls="cards", dy=19)

    s.append('<line x1="460" y1="153" x2="480" y2="153" stroke="#7C3AED" stroke-width="2.6" marker-end="url(#arr-p)"/>')

    box(484, 72, 174, 162, fill="#F3E8FF", stroke="#7C3AED", sw=1.8, rx=10)
    txt(571, 100, ["Welch Influence", "(N = 1 Invariant)"], cls="cardt", dy=21, color="#4C1D95")
    txt(571, 148, ["100 Frozen TFs (R)", "73 Co-Reg. Pairs", "r_corr = 0.968"], cls="cards", dy=19)

    # ---------- STAGE 1B (Bottom-Left): Frozen Visual Encoding ----------
    box(24, 536, 650, 224, fill="#EFF6FF", stroke="#2563EB", sw=2.0, rx=14, sh=True)
    txt(44, 566, ["Stage 1B: H&E Whole-Slide Visual Regression (H&E Only at Test)"], cls="stghdr", anchor="start", color="#1E40AF")

    box(42, 586, 178, 154, fill="#FFFFFF", stroke="#93C5FD", sw=1.5, rx=10)
    txt(131, 616, ["H&E WSI Patches", "(20×, 256×256)"], cls="cardt", dy=21)
    txt(131, 666, ["≤ 2,000 tiles/slide", "TCGA (37 sites)", "CPTAC-2 (N = 106)"], cls="cards", dy=19)

    s.append('<line x1="222" y1="663" x2="244" y2="663" stroke="#1E3A8A" stroke-width="2.6" marker-end="url(#arr-n)"/>')

    box(248, 586, 198, 154, fill="#FFFFFF", stroke="#93C5FD", sw=1.5, rx=10)
    txt(347, 616, ["Frozen Phikon-v2", "(DINOv2-Large)"], cls="cardt", dy=21, color="#1E3A8A")
    txt(347, 666, ["Slide stats [μ, σ]", "2,048-D float32", "Cached identically"], cls="cards", dy=19)

    s.append('<line x1="448" y1="663" x2="470" y2="663" stroke="#1E3A8A" stroke-width="2.6" marker-end="url(#arr-n)"/>')

    box(474, 586, 184, 154, fill="#DBEAFE", stroke="#2563EB", sw=1.8, rx=10)
    txt(566, 616, ["Nested RidgeCV", "(GCV α_k)"], cls="cardt", dy=21, color="#1E3A8A")
    txt(566, 666, ["Predicted R̂ (OOF)", "Inner-CV Gate", "r_inner > 0.30"], cls="cards", dy=19)

    # ---------- CENTER SHARED BOTTLENECK ----------
    box(114, 310, 470, 172, fill="#FFFFFF", stroke="#0F172A", sw=2.4, rx=14, sh=True)
    s.append('<rect x="114" y="310" width="470" height="44" rx="14" fill="#0F172A"/>')
    txt(349, 339, ["Shared CoRegNet Bottleneck (R  ↔  R̂)"], cls="stghdr", color="#FFFFFF")
    txt(349, 382, ["75.4 / 100 Active TFs (mean)  •  20 Complete-Linkage Modules"], cls="cardt", dy=22)
    txt(349, 412, ["5-Fold Site-Disjoint CV (Zero Hospital Overlap across 37 TSS)"], cls="cards", dy=20)
    txt(349, 444, ["Privileged RNA Supervision Drops Completely at Inference Time"], cls="badge", color="#0F766E")

    # Vertical arrows into Shared Bottleneck
    s.append('<line x1="349" y1="256" x2="349" y2="306" stroke="#7C3AED" stroke-width="3.0" stroke-dasharray="6,4" marker-end="url(#arr-p)"/>')
    s.append('<line x1="349" y1="534" x2="349" y2="486" stroke="#1E3A8A" stroke-width="3.0" marker-end="url(#arr-n)"/>')

    # ---------- STAGE 2 (Top-Right): Composition-Adjusted Predictability ----------
    box(748, 22, 748, 336, fill="#F0FDFA", stroke="#0D9488", sw=2.0, rx=14, sh=True)
    txt(768, 54, ["Stage 2: Composition-Adjusted Visual Predictability (Offline Filter)"], cls="stghdr", anchor="start", color="#0F766E")

    box(768, 74, 344, 122, fill="#FFFFFF", stroke="#5EEAD4", sw=1.5, rx=10)
    txt(940, 102, ["Linear Ridge & Nonlinear GBDT Nulls"], cls="cardt", color="#0F766E")
    txt(940, 130, ["8-D ESTIMATE RNA + Anatomical Site", "Strictly Nested Cross-Fitted R̂", "1,000 Site-Block Resamples (q < 0.05)"], cls="cards", dy=20)

    box(1132, 74, 344, 122, fill="#FFFFFF", stroke="#5EEAD4", sw=1.5, rx=10)
    txt(1304, 102, ["Matched Random Null Controls"], cls="cardt", color="#0F766E")
    txt(1304, 130, ["CoRegNet-100: 56/100 BOTH (r_ext=0.518)", "Rand (|A_k|,|R_k|): 41/100 (r_ext=0.263)", "Rand (R²_null-matched): 43/100 (0.329)"], cls="cards", dy=20)

    box(768, 212, 708, 126, fill="#CCFBF1", stroke="#0D9488", sw=1.6, rx=10)
    txt(1122, 240, ["Verified Epithelial CRC Programs & Cooperative Pairs"], cls="cardt", color="#115E59")
    txt(1122, 268, ["TCGA OOF r = 0.461 | r_partial = 0.368 | CPTAC-2 r_ext = 0.518 (97/100 CI > 0, 55/56 overlap)"], cls="cards", dy=20)
    txt(1122, 294, ["Top Dual-Null TFs: MEIS3, DACH1, BHLHE40, ASCL2, FOXA3, CREB3L1, SATB2, HNF4A"], cls="cards", dy=20)
    txt(1122, 320, ["Cooperative TF–TF Pairs (32/73 BOTH, CPTAC r = 0.483): CXXC5–HNF4A, ARID3A–HNF4A, NFIC–SMAD4"], cls="badge", color="#0F766E")

    # ---------- STAGE 3 (Bottom-Right): Unified H&E-Only Classification & Drift ----------
    box(748, 384, 748, 376, fill="#FFFFFF", stroke="#1E3A8A", sw=2.2, rx=14, sh=True)
    s.append('<rect x="748" y="384" width="748" height="44" rx="14" fill="#1E3A8A" fill-opacity="0.10"/>')
    txt(768, 414, ["Stage 3: Unified Single-Run H&E-Only Classification & Logit Drift"], cls="stghdr", anchor="start", color="#1E3A8A")

    box(768, 444, 344, 148, fill="#EFF6FF", stroke="#3B82F6", sw=1.6, rx=10)
    txt(940, 472, ["Cross-Fitted Linear CBM (H&E Only)"], cls="cardt", color="#1E3A8A")
    txt(940, 500, ["ElasticNet on R̂_cf (C=0.25 & Nested-CV)", "6 DNA/Pathology Endpoints:", "MSI-H • BRAF • TP53 • APC • KRAS • Stage", "Additive TF Attributions a_ik = w_k r̂_ik"], cls="cards", dy=20)

    box(1132, 444, 344, 148, fill="#FFF7ED", stroke="#D97706", sw=1.6, rx=10)
    txt(1304, 472, ["Representation & Calibration Controls"], cls="cardt", color="#B45309")
    txt(1304, 500, ["3-Seed ABMIL (AUROC-ES & Log-Loss)", "Nested/Fixed/L2 Probes • MeanPool-MLP", "Image-PCA (7/10/20/100D) • Perm. RNA", "Random CoRegNet & RNA-PCA CBMs"], cls="cards", dy=20)

    box(768, 608, 708, 134, fill="#F8FAFC", stroke="#475569", sw=1.6, rx=10)
    txt(1122, 636, ["Mechanistic Verification & External H&E-Only Transfer (CPTAC-2, Zero RNA)"], cls="cardt", color="#0F172A")
    txt(1122, 664, ["• Complete 24-Model Logit Drift ΔR²_adj(TSS|y): Between-Fold + Within-Fold (1,000 perms)"], cls="cards")
    txt(1122, 688, ["• Secondary Residual Ablation: 88.1% Shapley TF Share (5/5 folds non-partial)"], cls="cards")
    txt(1122, 712, ["• Measured-RNA Substitution: 80.0% Top-5 Driver Sign Concordance on 5/5 Folds"], cls="badge", color="#1E3A8A")

    # Connecting arrows from Shared Bottleneck -> Stage 2 and Stage 3
    s.append('<path d="M586,368 L698,368 L698,190 L744,190" fill="none" stroke="#0D9488" stroke-width="3.2" marker-end="url(#arr-t)"/>')
    s.append('<path d="M586,426 L698,426 L698,556 L744,556" fill="none" stroke="#1E3A8A" stroke-width="3.2" marker-end="url(#arr-n)"/>')

    # Bottom clean summary bar
    box(24, 774, 1472, 34, fill="#F0FDFA", stroke="#99F6E4", sw=1.2, rx=8)
    txt(760, 796, ["Strict Zero-Leakage Protocol:  0 TCGA/CPTAC Patients in CCLE GRN  •  N=1 Welch Scoring (Train-Only Baseline)  •  Frozen H&E-Only External Inference"], cls="foot")

    s.append("</svg>")
    return "\n".join(s), W, H


# ==============================================================================
# FIGURE S1: COHORTS, 37-TSS 5-FOLD SPLITS, AND ALL 6 ENDPOINTS
# ==============================================================================
def make_figS1(d: dict) -> tuple[str, int, int]:
    W, H = 1360, 560
    splits = list(csv.DictReader(open(ROOT / "data/splits/tcga_crc_tss_msi_balanced_5fold.csv")))
    msi_map = {r["patient_id"]: int(r["msi_high"]) for r in csv.DictReader(open(ROOT / "data/manifests/tcga_crc_msi_labels.csv")) if r["msi_high"].strip() != ""}
    fold_n = Counter()
    fold_tss = {f: set() for f in range(5)}
    fold_msi = Counter()
    fold_msi_n = Counter()
    for r in splits:
        f = int(r["fold"])
        pid = r["patient_id"]
        fold_n[f] += 1
        fold_tss[f].add(pid.split("-")[1])
        if pid in msi_map:
            fold_msi_n[f] += 1
            fold_msi[f] += msi_map[pid]

    s = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<style>",
        "  text { font-family: 'Segoe UI', Arial, Helvetica, sans-serif; fill: #0F172A; }",
        "  .ptitle { font-size: 16px; font-weight: 800; }",
        "  .axlbl  { font-size: 13px; font-weight: 700; fill: #334155; }",
        "  .tick   { font-size: 12px; fill: #475569; }",
        "  .val    { font-size: 11.5px; font-weight: 700; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
    ]

    # Panel A: Site-disjoint 5-fold splits
    s.append('<text x="28" y="34" class="ptitle">(A) TCGA-COAD/READ 5-Fold Site-Disjoint Splits (N = 609, 37 Hospitals)</text>')
    ax, ay, aw, ah = 76, 68, 540, 410
    s.append(f'<line x1="{ax}" y1="{ay+ah}" x2="{ax+aw}" y2="{ay+ah}" stroke="#334155" stroke-width="1.5"/>')
    s.append(f'<line x1="{ax}" y1="{ay}" x2="{ax}" y2="{ay+ah}" stroke="#334155" stroke-width="1.5"/>')
    for yv in (0, 50, 100, 150, 200):
        yy = ay + ah - (yv / 200.0) * ah
        s.append(f'<line x1="{ax}" y1="{yy:.1f}" x2="{ax+aw}" y2="{yy:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        s.append(f'<text x="{ax-10}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yv}</text>')
    s.append(f'<text x="24" y="{ay+ah/2:.1f}" transform="rotate(-90 24 {ay+ah/2:.1f})" text-anchor="middle" class="axlbl">Patients per Fold</text>')

    for fl in range(5):
        n_tot = fold_n[fl]
        n_tss = len(fold_tss[fl])
        rate = 100.0 * fold_msi[fl] / max(fold_msi_n[fl], 1)
        bx = ax + 30 + fl * 102
        bh = (n_tot / 200.0) * ah
        col = "#1E3A8A" if fl == 0 else "#2563EB"
        s.append(f'<rect x="{bx}" y="{ay+ah-bh:.1f}" width="64" height="{bh:.1f}" rx="5" fill="{col}" fill-opacity="0.88"/>')
        s.append(f'<text x="{bx+32}" y="{ay+ah-bh-22:.1f}" text-anchor="middle" class="val" fill="#0F172A">n={n_tot}</text>')
        s.append(f'<text x="{bx+32}" y="{ay+ah-bh-7:.1f}" text-anchor="middle" class="tick">{n_tss} TSS</text>')
        s.append(f'<rect x="{bx+4}" y="{ay+ah-32:.1f}" width="56" height="22" rx="4" fill="#FFFFFF" fill-opacity="0.92"/>')
        s.append(f'<text x="{bx+32}" y="{ay+ah-17:.1f}" text-anchor="middle" class="val" fill="#0F766E">{rate:.1f}%</text>')
        s.append(f'<text x="{bx+32}" y="{ay+ah+22}" text-anchor="middle" class="axlbl">Fold {fl}</text>')
    s.append(f'<text x="{ax+aw/2:.1f}" y="{ay+ah+48}" text-anchor="middle" class="tick">Boxes inside bars show MSI-H prevalence (15.0%–19.2%); Fold 0 = single large site (TSS AA)</text>')

    # Panel B: All 6 Endpoint Prevalences (TCGA vs CPTAC-2)
    bx0 = 696
    s.append(f'<text x="{bx0}" y="34" class="ptitle">(B) Harmonized DNA &amp; Pathologic Endpoint Prevalence (TCGA vs. CPTAC-2)</text>')
    px, py, pw, ph = bx0 + 50, 68, 580, 410
    s.append(f'<line x1="{px}" y1="{py+ph}" x2="{px+pw}" y2="{py+ph}" stroke="#334155" stroke-width="1.5"/>')
    s.append(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py+ph}" stroke="#334155" stroke-width="1.5"/>')
    for yv in (0, 20, 40, 60, 80):
        yy = py + ph - (yv / 85.0) * ph
        s.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        s.append(f'<text x="{px-10}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yv}%</text>')
    s.append(f'<text x="{bx0+10}" y="{py+ph/2:.1f}" transform="rotate(-90 {bx0+10} {py+ph/2:.1f})" text-anchor="middle" class="axlbl">Positive Prevalence (%)</text>')

    eps = [
        ("msi_high", "MSI-H"),
        ("braf_mut", "BRAF_mut"),
        ("kras_mut", "KRAS_mut"),
        ("stage_advanced", "Stage III/IV"),
        ("tp53_mut", "TP53_mut"),
        ("apc_mut", "APC_mut"),
    ]
    for i, (ek, elbl) in enumerate(eps):
        ev = d["stage1_rna_oracle"][ek]
        pt = 100.0 * ev["tcga_pos"] / ev["tcga_n"]
        pc = 100.0 * ev["cptac_pos"] / ev["cptac_n"]
        gx = px + 22 + i * 94
        ht = (pt / 85.0) * ph
        hc = (pc / 85.0) * ph
        s.append(f'<rect x="{gx}" y="{py+ph-ht:.1f}" width="32" height="{ht:.1f}" rx="4" fill="#2563EB"/>')
        s.append(f'<text x="{gx+16}" y="{py+ph-ht-6:.1f}" text-anchor="middle" class="val" fill="#1E3A8A">{pt:.0f}%</text>')
        s.append(f'<rect x="{gx+36}" y="{py+ph-hc:.1f}" width="32" height="{hc:.1f}" rx="4" fill="#0D9488"/>')
        s.append(f'<text x="{gx+52}" y="{py+ph-hc-6:.1f}" text-anchor="middle" class="val" fill="#0F766E">{pc:.0f}%</text>')
        s.append(f'<text x="{gx+34}" y="{py+ph+20}" text-anchor="middle" class="axlbl">{esc(elbl)}</text>')
        s.append(f'<text x="{gx+34}" y="{py+ph+36}" text-anchor="middle" class="tick">{ev["tcga_pos"]}/{ev["tcga_n"]} | {ev["cptac_pos"]}/{ev["cptac_n"]}</text>')

    # Legend
    s.append(f'<rect x="{px+350}" y="{py+6}" width="14" height="14" rx="3" fill="#2563EB"/>')
    s.append(f'<text x="{px+370}" y="{py+18}" class="tick" style="font-weight:700">TCGA-COAD/READ</text>')
    s.append(f'<rect x="{px+492}" y="{py+6}" width="14" height="14" rx="3" fill="#0D9488"/>')
    s.append(f'<text x="{px+512}" y="{py+18}" class="tick" style="font-weight:700">CPTAC-2</text>')

    s.append("</svg>")
    return "\n".join(s), W, H


# ==============================================================================
# FIGURE 2: STAGE 1 PURE CoRegNet-COAD (CCLE) BENCHMARK (4 PANELS)
# ==============================================================================
def make_fig2(d: dict) -> tuple[str, int, int]:
    W, H = 1480, 960
    arr = np.load(V7_DIR / "coregnet_v7_plot_arrays.npz", allow_pickle=True)
    corr_f0 = arr["corr_f0"]
    mod_ord = arr["module_order"]
    mod_sizes = arr["module_sizes"]
    sh = d["stage1_cross_cohort_shift"]

    s = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<style>",
        "  text { font-family: 'Segoe UI', Arial, Helvetica, sans-serif; fill: #0F172A; }",
        "  .ptitle { font-size: 16px; font-weight: 800; }",
        "  .axlbl  { font-size: 13px; font-weight: 700; fill: #334155; }",
        "  .tick   { font-size: 11.5px; fill: #475569; }",
        "  .val    { font-size: 11.5px; font-weight: 700; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
    ]

    # ---- Panel A: Cross-Cohort Structure Preservation (Welch modes) ----
    s.append('<text x="26" y="34" class="ptitle">(A) Cross-Cohort Structure Preservation (TCGA ↔ CPTAC-2, 4,950 TF Pairs)</text>')
    ax, ay, aw, ah = 84, 68, 590, 340
    s.append(f'<line x1="{ax}" y1="{ay+ah}" x2="{ax+aw}" y2="{ay+ah}" stroke="#334155" stroke-width="1.5"/>')
    s.append(f'<line x1="{ax}" y1="{ay}" x2="{ax}" y2="{ay+ah}" stroke="#334155" stroke-width="1.5"/>')
    for yv in (0.0, 0.25, 0.50, 0.75, 1.0):
        yy = ay + ah - yv * ah
        s.append(f'<line x1="{ax}" y1="{yy:.1f}" x2="{ax+aw}" y2="{yy:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        s.append(f'<text x="{ax-10}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yv:.2f}</text>')

    modes = [
        ("Welch z-base\n(Primary)", sh["welch_zscore_baseline"]["inter_tf_corr_matrix_r"], sh["welch_zscore_baseline"]["median_sigma_ratio"], "#1E3A8A"),
        ("Rank-Welch\n(Sensitivity)", sh["welch_rank_baseline"]["inter_tf_corr_matrix_r"], sh["welch_rank_baseline"]["median_sigma_ratio"], "#0D9488"),
        ("Welch z\n(No Baseline)", sh["welch_zscore_nobase"]["inter_tf_corr_matrix_r"], sh["welch_zscore_nobase"]["median_sigma_ratio"], "#7C3AED"),
    ]
    for i, (lbl, r_mat, srat, col) in enumerate(modes):
        gx = ax + 48 + i * 184
        h1 = r_mat * ah
        h2 = srat * ah
        s.append(f'<rect x="{gx}" y="{ay+ah-h1:.1f}" width="48" height="{h1:.1f}" rx="5" fill="{col}"/>')
        s.append(f'<text x="{gx+24}" y="{ay+ah-h1-7:.1f}" text-anchor="middle" class="val" fill="{col}">{r_mat:.3f}</text>')
        s.append(f'<rect x="{gx+56}" y="{ay+ah-h2:.1f}" width="48" height="{h2:.1f}" rx="5" fill="{col}" fill-opacity="0.38" stroke="{col}" stroke-width="1.4"/>')
        s.append(f'<text x="{gx+80}" y="{ay+ah-h2-7:.1f}" text-anchor="middle" class="val" fill="#334155">{srat:.3f}</text>')
        for li, part in enumerate(lbl.split("\n")):
            s.append(f'<text x="{gx+52}" y="{ay+ah+20+li*15}" text-anchor="middle" class="axlbl">{esc(part)}</text>')
    s.append(f'<rect x="{ax+12}" y="{ay+ah-62}" width="318" height="46" rx="8" fill="#F0FDFA" stroke="#0D9488" stroke-width="1.2"/>')
    s.append(f'<text x="{ax+24}" y="{ay+ah-42}" class="val" fill="#0F766E">Within-TCGA z-baseline vs. rank-Welch:</text>')
    s.append(f'<text x="{ax+24}" y="{ay+ah-24}" class="val" fill="#0F172A">Median Pearson r = {sh["within_tcga_zscore_vs_rank_median_r"]:.4f} (zero CPTAC-2 leakage)</text>')
    # Legend neatly above bars in top margin of Panel A
    s.append(f'<rect x="{ax+290}" y="{ay-18}" width="12" height="12" rx="2" fill="#1E3A8A"/>')
    s.append(f'<text x="{ax+307}" y="{ay-8}" class="tick">Inter-TF Matrix r</text>')
    s.append(f'<rect x="{ax+420}" y="{ay-18}" width="12" height="12" rx="2" fill="#1E3A8A" fill-opacity="0.38" stroke="#1E3A8A"/>')
    s.append(f'<text x="{ax+437}" y="{ay-8}" class="tick">σ Ratio (CPTAC/TCGA)</text>')

    # ---- Panel B: 6-Endpoint Stage 1 RNA-Oracle (CoRegNet vs 50-Seed Random & Baselines) ----
    bx0 = 736
    s.append(f'<text x="{bx0}" y="34" class="ptitle">(B) Stage 1 RNA-Oracle Across All 6 Endpoints (CoRegNet Beats 50-Seed Random)</text>')
    px, py, pw, ph = bx0 + 115, 68, 595, 340
    s.append(f'<line x1="{px}" y1="{py+ph}" x2="{px+pw}" y2="{py+ph}" stroke="#334155" stroke-width="1.5"/>')
    s.append(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py+ph}" stroke="#334155" stroke-width="1.5"/>')
    for xv in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        xx = px + ((xv - 0.5) / 0.52) * pw
        s.append(f'<line x1="{xx:.1f}" y1="{py}" x2="{xx:.1f}" y2="{py+ph}" stroke="#E2E8F0" stroke-width="1"/>')
        s.append(f'<text x="{xx:.1f}" y="{py+ph+18}" text-anchor="middle" class="tick">{xv:.1f}</text>')
    s.append(f'<text x="{px+pw/2:.1f}" y="{py+ph+38}" text-anchor="middle" class="axlbl">Bulk-RNA Upper-Bound AUROC (Circles: TCGA OOF • Diamonds: CPTAC-2)</text>')

    eps = [
        ("msi_high", "MSI-H"),
        ("braf_mut", "BRAF_mut"),
        ("tp53_mut", "TP53_mut"),
        ("kras_mut", "KRAS_mut"),
        ("apc_mut", "APC_mut"),
        ("stage_advanced", "Stage III/IV"),
    ]
    for i, (ek, elbl) in enumerate(eps):
        yc = py + 28 + i * 54
        ev = d["stage1_rna_oracle"][ek]["models"]
        s.append(f'<text x="{px-10}" y="{yc+5}" text-anchor="end" class="axlbl">{esc(elbl)}</text>')
        if i % 2 == 1:
            s.append(f'<rect x="{px+1}" y="{yc-24}" width="{pw-1}" height="48" fill="#F8FAFC"/>')

        # 50-seed random 5th-95th band (TCGA gray, CPTAC teal-tinted)
        r_lo, r_hi = ev["random_coregnet_50seeds"]["tcga_p05_p95"]
        x_lo = px + ((max(0.5, r_lo) - 0.5) / 0.52) * pw
        x_hi = px + ((min(1.01, r_hi) - 0.5) / 0.52) * pw
        s.append(f'<rect x="{x_lo:.1f}" y="{yc-14}" width="{max(2, x_hi-x_lo):.1f}" height="12" rx="3" fill="#CBD5E1"/>')
        r_m = ev["random_coregnet_50seeds"]["tcga_mean_sd"][0]
        xm_r = px + ((r_m - 0.5) / 0.52) * pw
        s.append(f'<circle cx="{xm_r:.1f}" cy="{yc-8}" r="4" fill="#64748B"/>')

        c_lo, c_hi = ev["random_coregnet_50seeds"]["cptac_p05_p95"]
        xc_lo = px + ((max(0.5, c_lo) - 0.5) / 0.52) * pw
        xc_hi = px + ((min(1.01, c_hi) - 0.5) / 0.52) * pw
        s.append(f'<rect x="{xc_lo:.1f}" y="{yc+2}" width="{max(2, xc_hi-xc_lo):.1f}" height="12" rx="3" fill="#CCFBF1"/>')
        c_m = ev["random_coregnet_50seeds"]["cptac_mean_sd"][0]
        xmc_r = px + ((c_m - 0.5) / 0.52) * pw
        s.append(f'<polygon points="{xmc_r:.1f},{yc+3} {xmc_r+5:.1f},{yc+8} {xmc_r:.1f},{yc+13} {xmc_r-5:.1f},{yc+8}" fill="#64748B"/>')

        # CoRegNet-COAD (Primary Welch z-baseline)
        t_v = ev["coregnet_z"]["tcga"]["auroc"]
        c_v = ev["coregnet_z"]["cptac"]["auroc"]
        xt = px + ((t_v - 0.5) / 0.52) * pw
        xc = px + ((c_v - 0.5) / 0.52) * pw
        # PCA-100 small orange marker (drawn slightly above row center so never collides with label)
        pt_v = ev["pca_100"]["tcga"]["auroc"]
        xpt = px + ((pt_v - 0.5) / 0.52) * pw
        s.append(f'<rect x="{xpt-3.5:.1f}" y="{yc-21.5}" width="7" height="7" fill="#EA580C"/>')
        s.append(f'<circle cx="{xt:.1f}" cy="{yc-8}" r="6.5" fill="#1E3A8A" stroke="#FFFFFF" stroke-width="1.3"/>')
        s.append(f'<text x="{xt+9:.1f}" y="{yc-4}" class="val" fill="#1E3A8A">{t_v:.3f}</text>')
        s.append(f'<polygon points="{xc:.1f},{yc+1} {xc+7:.1f},{yc+8} {xc:.1f},{yc+15} {xc-7:.1f},{yc+8}" fill="#0D9488" stroke="#FFFFFF" stroke-width="1.2"/>')
        s.append(f'<text x="{xc+9:.1f}" y="{yc+12}" class="val" fill="#0F766E">{c_v:.3f}</text>')

    # Legend top-left of Panel B
    s.append(f'<circle cx="{px+16}" cy="{py+ph+55}" r="5.5" fill="#1E3A8A"/>')
    s.append(f'<text x="{px+28}" y="{py+ph+59}" class="tick">CoRegNet TCGA</text>')
    s.append(f'<polygon points="{px+142},{py+ph+49} {px+148},{py+ph+55} {px+142},{py+ph+61} {px+136},{py+ph+55}" fill="#0D9488"/>')
    s.append(f'<text x="{px+154}" y="{py+ph+59}" class="tick">CoRegNet CPTAC</text>')
    s.append(f'<rect x="{px+272}" y="{py+ph+49}" width="16" height="10" rx="2" fill="#CBD5E1"/>')
    s.append(f'<text x="{px+294}" y="{py+ph+59}" class="tick">50-Seed Random (p05–p95)</text>')
    s.append(f'<rect x="{px+464}" y="{py+ph+51}" width="8" height="8" fill="#EA580C"/>')
    s.append(f'<text x="{px+478}" y="{py+ph+59}" class="tick">RNA-PCA (TCGA)</text>')

    # ---- Panel C: 200-Bootstrap Driver Stability (MSI-H & BRAF_mut) ----
    cy0 = 492
    s.append(f'<text x="26" y="{cy0}" class="ptitle">(C) 200-Bootstrap ElasticNet Driver Sign Stability (Stage 1: MSI-H &amp; BRAF_mut)</text>')
    cx, cy, cw, ch = 128, cy0 + 26, 540, 390
    s.append(f'<line x1="{cx+cw/2:.1f}" y1="{cy}" x2="{cx+cw/2:.1f}" y2="{cy+ch}" stroke="#334155" stroke-width="1.4"/>')
    bs_msi = d["stage1_bootstrap_stability"]["msi_high"]["top_tfs"][:6]
    bs_braf = d["stage1_bootstrap_stability"]["braf_mut"]["top_tfs"][:6]
    rows_c = [("MSI-H", r, "#1E3A8A", "#DC2626") for r in bs_msi] + [("BRAF", r, "#0D9488", "#EA580C") for r in bs_braf]
    xm_c = cx + cw / 2.0
    max_w = 1.05
    for idx, (tag, r, col_neg, col_pos) in enumerate(rows_c):
        yy = cy + 16 + idx * 31
        if idx == 6:
            s.append(f'<line x1="{cx-90}" y1="{yy-12}" x2="{cx+cw}" y2="{yy-12}" stroke="#94A3B8" stroke-dasharray="4,3"/>')
        mw = float(r["mean_w"])
        st = float(r["sign_stab"]) * 100.0
        bw = abs(mw) / max_w * (cw * 0.43)
        col = col_pos if mw >= 0 else col_neg
        s.append(f'<text x="{cx-10}" y="{yy+5}" text-anchor="end" class="val">{esc(r["tf"])} <tspan class="tick">({tag})</tspan></text>')
        if mw >= 0:
            s.append(f'<rect x="{xm_c+1:.1f}" y="{yy-8}" width="{bw:.1f}" height="17" rx="3" fill="{col}" fill-opacity="0.88"/>')
            s.append(f'<text x="{xm_c+bw+6:.1f}" y="{yy+4}" class="tick">{mw:+.2f} ({st:.0f}%)</text>')
        else:
            s.append(f'<rect x="{xm_c-bw-1:.1f}" y="{yy-8}" width="{bw:.1f}" height="17" rx="3" fill="{col}" fill-opacity="0.88"/>')
            s.append(f'<text x="{xm_c-bw-6:.1f}" y="{yy+4}" text-anchor="end" class="tick">{mw:+.2f} ({st:.0f}%)</text>')
    s.append(f'<text x="{xm_c:.1f}" y="{cy+ch+22}" text-anchor="middle" class="axlbl">Mean Bootstrap Weight (Sign Consistency % across 200 Resamples)</text>')

    # ---- Panel D: 100x100 CoRegNet TF Correlation Matrix Ordered by 20 Modules ----
    dx0 = 736
    s.append(f'<text x="{dx0}" y="{cy0}" class="ptitle">(D) 100×100 CoRegNet-COAD Correlation Matrix (20 Complete-Linkage Modules)</text>')
    hx, hy, hsz = dx0 + 135, cy0 + 26, 380
    cell = hsz / 100.0
    C_ord = corr_f0[np.ix_(mod_ord, mod_ord)]
    for r_i in range(100):
        for c_i in range(100):
            s.append(f'<rect x="{hx + c_i*cell:.2f}" y="{hy + r_i*cell:.2f}" width="{cell+0.15:.2f}" height="{cell+0.15:.2f}" fill="{corr_to_hex(C_ord[r_i, c_i])}"/>')
    # Draw module boundaries
    pos = 0
    for msz in mod_sizes:
        x0_m = hx + pos * cell
        y0_m = hy + pos * cell
        w_m = int(msz) * cell
        s.append(f'<rect x="{x0_m:.2f}" y="{y0_m:.2f}" width="{w_m:.2f}" height="{w_m:.2f}" fill="none" stroke="#0F172A" stroke-width="0.9"/>')
        pos += int(msz)
    s.append(f'<rect x="{hx}" y="{hy}" width="{hsz}" height="{hsz}" fill="none" stroke="#0F172A" stroke-width="1.5"/>')
    # Colorbar
    cbx = hx + hsz + 24
    for step in range(40):
        val = 1.0 - 2.0 * step / 39.0
        s.append(f'<rect x="{cbx}" y="{hy + step*(hsz/40.0):.2f}" width="16" height="{hsz/40.0+0.4:.2f}" fill="{corr_to_hex(val)}"/>')
    s.append(f'<rect x="{cbx}" y="{hy}" width="16" height="{hsz}" fill="none" stroke="#334155" stroke-width="1"/>')
    s.append(f'<text x="{cbx+24}" y="{hy+10}" class="tick">+1.0</text>')
    s.append(f'<text x="{cbx+24}" y="{hy+hsz/2+4:.1f}" class="tick">0.0</text>')
    s.append(f'<text x="{cbx+24}" y="{hy+hsz}" class="tick">−1.0</text>')
    s.append(f'<text x="{hx+hsz/2:.1f}" y="{hy+hsz+22}" text-anchor="middle" class="axlbl">100 Frozen CoRegNet-COAD TFs (Fold 0 Train; Effective Rank = {sh["welch_zscore_baseline"]["effective_rank"]:.2f})</text>')

    s.append("</svg>")
    return "\n".join(s), W, H


# ==============================================================================
# FIGURE 3: STAGE 2 COMPOSITION-ADJUSTED PREDICTABILITY (4 PANELS)
# ==============================================================================
def make_fig3(d: dict) -> tuple[str, int, int]:
    W, H = 1480, 960
    s2_t = list(csv.DictReader(open(V7_DIR / "stage2_coregnet_tcga.csv")))
    s2_c = list(csv.DictReader(open(V7_DIR / "stage2_coregnet_cptac.csv")))
    s2_c_map = {r["tf"]: r for r in s2_c}
    s2_sum = d["stage2_summary"]

    s = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<style>",
        "  text { font-family: 'Segoe UI', Arial, Helvetica, sans-serif; fill: #0F172A; }",
        "  .ptitle { font-size: 15.5px; font-weight: 800; }",
        "  .axlbl  { font-size: 13px; font-weight: 700; fill: #334155; }",
        "  .tick   { font-size: 11.5px; fill: #475569; }",
        "  .val    { font-size: 11px; font-weight: 700; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
    ]

    # ---- Panel A: Top 15 Dual-Null CoRegNet TFs (Ranked by r_partial, R2_null > 0) ----
    s.append('<text x="26" y="34" class="ptitle">(A) Top 15 CoRegNet TFs Passing Both Ridge &amp; GBDT Nulls (Ranked by r_partial)</text>')
    top15 = [r for r in s2_t if r["sig_beyond_comp_ridge"] == "True" and r["sig_beyond_comp_gbdt"] == "True" and float(r["r2_comp_null_ridge"]) > 0]
    top15.sort(key=lambda r: -float(r["r_partial"]))
    top15 = top15[:15]

    ax, ay, aw, ah = 104, 62, 575, 365
    s.append(f'<line x1="{ax}" y1="{ay+ah}" x2="{ax+aw}" y2="{ay+ah}" stroke="#334155" stroke-width="1.4"/>')
    s.append(f'<line x1="{ax}" y1="{ay}" x2="{ax}" y2="{ay+ah}" stroke="#334155" stroke-width="1.4"/>')
    for xv in (0.0, 0.2, 0.4, 0.6):
        xx = ax + (xv / 0.72) * aw
        s.append(f'<line x1="{xx:.1f}" y1="{ay}" x2="{xx:.1f}" y2="{ay+ah}" stroke="#E2E8F0" stroke-width="1"/>')
        s.append(f'<text x="{xx:.1f}" y="{ay+ah+16}" text-anchor="middle" class="tick">{xv:.1f}</text>')
    for i, r in enumerate(top15):
        yy = ay + 12 + i * 23.6
        rp = float(r["r_partial"])
        drg = float(r["delta_r2_gbdt_clipped"])
        s.append(f'<text x="{ax-8}" y="{yy+5}" text-anchor="end" class="val">{esc(r["tf"])}</text>')
        w_rp = (rp / 0.72) * aw
        w_dg = (drg / 0.72) * aw
        s.append(f'<rect x="{ax+1}" y="{yy-8}" width="{w_rp:.1f}" height="9" rx="2" fill="#0D9488"/>')
        s.append(f'<rect x="{ax+1}" y="{yy+2}" width="{w_dg:.1f}" height="7" rx="2" fill="#1E3A8A"/>')
        s.append(f'<text x="{ax+w_rp+6:.1f}" y="{yy+3}" class="tick">{rp:.2f} (ΔR²_G={drg:+.2f})</text>')
    # Single-line legend neatly above top axis of Panel A (zero overlap with bars or labels!)
    s.append(f'<rect x="{ax+260}" y="{ay-16}" width="12" height="9" rx="2" fill="#0D9488"/>')
    s.append(f'<text x="{ax+277}" y="{ay-8}" class="tick">Partial r (r_partial)</text>')
    s.append(f'<rect x="{ax+405}" y="{ay-16}" width="12" height="9" rx="2" fill="#1E3A8A"/>')
    s.append(f'<text x="{ax+422}" y="{ay-8}" class="tick">Clipped ΔR²_+ (GBDT)</text>')
    s.append(f'<text x="{ax+aw/2:.1f}" y="{ay+ah+36}" text-anchor="middle" class="axlbl">Composition-Adjusted Predictability (TCGA N = 609, 1,000 Site-Block Resamples)</text>')

    # ---- Panel B: All 100 TFs Scatter + CoRegNet vs Matched Random Bar Inset ----
    bx0 = 736
    s.append(f'<text x="{bx0}" y="34" class="ptitle">(B) All 100 TFs (r_OOF vs. ΔR²_+ GBDT) &amp; Matched Random Controls</text>')
    px, py, pw, ph = bx0 + 62, 62, 648, 365
    s.append(f'<line x1="{px}" y1="{py+ph}" x2="{px+pw}" y2="{py+ph}" stroke="#334155" stroke-width="1.4"/>')
    s.append(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py+ph}" stroke="#334155" stroke-width="1.4"/>')
    for xv in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        xx = px + ((xv - 0.05) / 0.62) * pw
        s.append(f'<line x1="{xx:.1f}" y1="{py}" x2="{xx:.1f}" y2="{py+ph}" stroke="#E2E8F0" stroke-width="1"/>')
        s.append(f'<text x="{xx:.1f}" y="{py+ph+16}" text-anchor="middle" class="tick">{xv:.1f}</text>')
    # r = 0.30 gate line
    xg = px + ((0.30 - 0.05) / 0.62) * pw
    s.append(f'<line x1="{xg:.1f}" y1="{py}" x2="{xg:.1f}" y2="{py+ph}" stroke="#64748B" stroke-dasharray="5,3" stroke-width="1.4"/>')
    for yv in (0.0, 0.05, 0.10, 0.15, 0.20):
        yy = py + ph - (yv / 0.22) * ph
        s.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        s.append(f'<text x="{px-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yv:.2f}</text>')

    for r in s2_t:
        rx = px + ((max(0.06, float(r["r_oof"])) - 0.05) / 0.62) * pw
        ry = py + ph - (min(0.215, max(0.0, float(r["delta_r2_gbdt_clipped"]))) / 0.22) * ph
        sr = r["sig_beyond_comp_ridge"] == "True"
        sg = r["sig_beyond_comp_gbdt"] == "True"
        col = "#0D9488" if (sr and sg) else ("#2563EB" if sr else ("#F59E0B" if sg else "#94A3B8"))
        rad = 5.0 if (sr and sg) else 4.0
        s.append(f'<circle cx="{rx:.1f}" cy="{ry:.1f}" r="{rad}" fill="{col}" fill-opacity="0.82" stroke="#FFFFFF" stroke-width="0.7"/>')
        if r["tf"] in {"MEIS3", "DACH1", "BHLHE40", "CREB3L1", "ASCL2", "SATB2", "HNF4A", "TFAP2A"}:
            s.append(f'<text x="{rx+6:.1f}" y="{ry-4:.1f}" class="val" fill="#0F172A">{esc(r["tf"])}</text>')

    # Inset comparison card inside top-left of Panel B (CoRegNet vs Random-Std vs Random-R2Match!)
    ix, iy, iw, ih = px + 12, py + 8, 290, 126
    s.append(f'<rect x="{ix}" y="{iy}" width="{iw}" height="{ih}" rx="8" fill="#F8FAFC" stroke="#475569" stroke-width="1.2"/>')
    s.append(f'<text x="{ix+10}" y="{iy+18}" class="val" fill="#0F172A">CoRegNet vs. Matched Random Controls</text>')
    comp_rows = [
        ("CoRegNet-100", s2_sum["coregnet_100"]["n_both"], s2_sum["coregnet_100"]["median_r_oof"], s2_sum["coregnet_100"]["median_r_ext"], "#0D9488"),
        ("CoReg-Pairs (73)", round(100 * s2_sum["cooperative_pairs"]["n_both"] / 73), s2_sum["cooperative_pairs"]["median_r_oof"], s2_sum["cooperative_pairs"]["median_r_ext"], "#2563EB"),
        ("Rand (R²-matched)", s2_sum["random_r2null_matched"]["n_both"], s2_sum["random_r2null_matched"]["median_r_oof"], s2_sum["random_r2null_matched"]["median_r_ext"], "#D97706"),
        ("Rand (|A|,|R| std)", s2_sum["random_std_matched"]["n_both"], s2_sum["random_std_matched"]["median_r_oof"], s2_sum["random_std_matched"]["median_r_ext"], "#64748B"),
    ]
    for ci, (clbl, pct_b, rt_m, rc_m, ccol) in enumerate(comp_rows):
        ry_i = iy + 36 + ci * 22
        s.append(f'<text x="{ix+10}" y="{ry_i+4}" class="tick" style="font-weight:700;fill:{ccol}">{esc(clbl)}</text>')
        s.append(f'<text x="{ix+132}" y="{ry_i+4}" class="tick">{pct_b}% | r={rt_m:.2f} | ext={rc_m:.2f}</text>')
    s.append(f'<text x="{px+pw/2:.1f}" y="{py+ph+36}" text-anchor="middle" class="axlbl">TCGA 5-Fold OOF Correlation r (56 Both • 20 Ridge • 2 GBDT • 22 Neither)</text>')

    # ---- Panel C: Within-Subtype Visual Predictability (MSI-H vs MSS) ----
    cy0 = 496
    s.append(f'<text x="26" y="{cy0}" class="ptitle">(C) Within-Subtype Predictability Across All 100 TFs (MSI-H vs. MSS)</text>')
    cx, cy, cw, ch = 84, cy0 + 26, 595, 370
    s.append(f'<line x1="{cx}" y1="{cy+ch}" x2="{cx+cw}" y2="{cy+ch}" stroke="#334155" stroke-width="1.4"/>')
    s.append(f'<line x1="{cx}" y1="{cy}" x2="{cx}" y2="{cy+ch}" stroke="#334155" stroke-width="1.4"/>')
    for v in (0.0, 0.2, 0.4, 0.6):
        xx = cx + (v / 0.72) * cw
        yy = cy + ch - (v / 0.72) * ch
        s.append(f'<line x1="{xx:.1f}" y1="{cy}" x2="{xx:.1f}" y2="{cy+ch}" stroke="#E2E8F0" stroke-width="1"/>')
        s.append(f'<line x1="{cx}" y1="{yy:.1f}" x2="{cx+cw}" y2="{yy:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        s.append(f'<text x="{xx:.1f}" y="{cy+ch+16}" text-anchor="middle" class="tick">{v:.1f}</text>')
        s.append(f'<text x="{cx-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{v:.1f}</text>')
    # Diagonal
    s.append(f'<line x1="{cx}" y1="{cy+ch}" x2="{cx+cw}" y2="{cy}" stroke="#94A3B8" stroke-dasharray="5,3" stroke-width="1.3"/>')
    msi_rs, mss_rs = [], []
    for r in s2_t:
        rm = float(r["r_within_pos"])
        rs = float(r["r_within_neg"])
        msi_rs.append(rm)
        mss_rs.append(rs)
        rx = cx + (max(0.0, min(0.71, rs)) / 0.72) * cw
        ry = cy + ch - (max(0.0, min(0.71, rm)) / 0.72) * ch
        both = r["sig_beyond_comp_ridge"] == "True" and r["sig_beyond_comp_gbdt"] == "True"
        s.append(f'<circle cx="{rx:.1f}" cy="{ry:.1f}" r="{4.8 if both else 3.6}" fill="{"#0D9488" if both else "#94A3B8"}" fill-opacity="0.82"/>')
    s.append(f'<rect x="{cx+14}" y="{cy+12}" width="262" height="44" rx="7" fill="#F0FDFA" stroke="#0D9488" stroke-width="1.2"/>')
    s.append(f'<text x="{cx+24}" y="{cy+30}" class="val" fill="#0F766E">Positive in 100/100 TFs in BOTH classes:</text>')
    s.append(f'<text x="{cx+24}" y="{cy+47}" class="tick">Median r = {np.median(msi_rs):.3f} (MSI-H) | {np.median(mss_rs):.3f} (MSS)</text>')
    s.append(f'<text x="{cx+cw/2:.1f}" y="{cy+ch+38}" text-anchor="middle" class="axlbl">Within-MSS Correlation r (n = 480)</text>')
    s.append(f'<text x="24" y="{cy+ch/2:.1f}" transform="rotate(-90 24 {cy+ch/2:.1f})" text-anchor="middle" class="axlbl">Within-MSI-H Correlation r (n = 95)</text>')

    # ---- Panel D: External H&E-Only CPTAC-2 Transfer (Top 16 TFs, 97/100 CI > 0!) ----
    dx0 = 736
    s.append(f'<text x="{dx0}" y="{cy0}" class="ptitle">(D) External H&amp;E-Only Transfer on CPTAC-2 (N = 106; Median r = 0.518, 97/100 CI &gt; 0)</text>')
    ex, ey, ew, eh = dx0 + 100, cy0 + 26, 610, 370
    s.append(f'<line x1="{ex}" y1="{ey+eh}" x2="{ex+ew}" y2="{ey+eh}" stroke="#334155" stroke-width="1.4"/>')
    s.append(f'<line x1="{ex}" y1="{ey}" x2="{ex}" y2="{ey+eh}" stroke="#334155" stroke-width="1.4"/>')
    for xv in (0.0, 0.2, 0.4, 0.6, 0.8):
        xx = ex + (xv / 0.88) * ew
        s.append(f'<line x1="{xx:.1f}" y1="{ey}" x2="{xx:.1f}" y2="{ey+eh}" stroke="#E2E8F0" stroke-width="1"/>')
        s.append(f'<text x="{xx:.1f}" y="{ey+eh+16}" text-anchor="middle" class="tick">{xv:.1f}</text>')

    s2_both_set = {r["tf"] for r in s2_t if r["sig_beyond_comp_ridge"] == "True" and r["sig_beyond_comp_gbdt"] == "True"}
    top16_ext = sorted(s2_c, key=lambda r: -float(r["r_ext"]))[:16]
    for i, r in enumerate(top16_ext):
        yy = ey + 11 + i * 22.4
        re = float(r["r_ext"])
        lo, hi = ast.literal_eval(r["r_ext_ci"])
        is_b = r["tf"] in s2_both_set
        col = "#0D9488" if is_b else "#2563EB"
        s.append(f'<text x="{ex-8}" y="{yy+4}" text-anchor="end" class="val" fill="{col}">{esc(r["tf"])}</text>')
        w_e = (re / 0.88) * ew
        xlo = ex + (max(0.0, lo) / 0.88) * ew
        xhi = ex + (min(0.87, hi) / 0.88) * ew
        s.append(f'<rect x="{ex+1}" y="{yy-7}" width="{w_e:.1f}" height="14" rx="3" fill="{col}" fill-opacity="0.82"/>')
        s.append(f'<line x1="{xlo:.1f}" y1="{yy}" x2="{xhi:.1f}" y2="{yy}" stroke="#0F172A" stroke-width="1.5"/>')
        s.append(f'<text x="{xhi+6:.1f}" y="{yy+4}" class="tick">{re:.3f}</text>')
    s.append(f'<text x="{ex+ew/2:.1f}" y="{ey+eh+38}" text-anchor="middle" class="axlbl">External CPTAC-2 Pearson r [95% CI] (Teal = Also Passes TCGA Dual Null: 55/56 Overlap)</text>')

    s.append("</svg>")
    return "\n".join(s), W, H


# ==============================================================================
# FIGURE 4: STAGE 3 MULTI-ENDPOINT AUROC, COMPLETE LOGIT DRIFT, SHAPLEY & RNA SUB
# ==============================================================================
def make_fig4(d: dict) -> tuple[str, int, int]:
    W, H = 1480, 960
    s3 = d["stage3_unified"]
    diag = d["stage3_msi_diagnostics"]

    s = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<style>",
        "  text { font-family: 'Segoe UI', Arial, Helvetica, sans-serif; fill: #0F172A; }",
        "  .ptitle { font-size: 15.5px; font-weight: 800; }",
        "  .axlbl  { font-size: 13px; font-weight: 700; fill: #334155; }",
        "  .tick   { font-size: 11px; fill: #475569; }",
        "  .val    { font-size: 11px; font-weight: 700; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
    ]

    # ---- Panel A: Multi-Endpoint Stage 3 H&E-Only AUROC (MSI-H, BRAF, TP53, APC, KRAS, Stage) ----
    s.append('<text x="26" y="34" class="ptitle">(A) Stage 3 Unified H&amp;E-Only AUROC Across 6 Endpoints (TCGA OOF / CPTAC-2)</text>')
    ax, ay, aw, ah = 84, 68, 610, 340
    s.append(f'<line x1="{ax}" y1="{ay+ah}" x2="{ax+aw}" y2="{ay+ah}" stroke="#334155" stroke-width="1.4"/>')
    s.append(f'<line x1="{ax}" y1="{ay}" x2="{ax}" y2="{ay+ah}" stroke="#334155" stroke-width="1.4"/>')
    for yv in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        yy = ay + ah - ((yv - 0.4) / 0.62) * ah
        s.append(f'<line x1="{ax}" y1="{yy:.1f}" x2="{ax+aw}" y2="{yy:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        s.append(f'<text x="{ax-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yv:.1f}</text>')
    y05 = ay + ah - ((0.5 - 0.4) / 0.62) * ah
    s.append(f'<line x1="{ax}" y1="{y05:.1f}" x2="{ax+aw}" y2="{y05:.1f}" stroke="#94A3B8" stroke-dasharray="4,3"/>')

    eps_s3 = [
        ("msi_high", "MSI-H"),
        ("braf_mut", "BRAF"),
        ("tp53_mut", "TP53"),
        ("apc_mut", "APC"),
        ("kras_mut", "KRAS"),
        ("stage_advanced", "Stage"),
    ]
    mod_bars = [
        ("coregnet_nested_cv", "CoRegNet (Nested)", "#1E3A8A"),
        ("rna_pca_cbm", "RNA-PCA CBM", "#0D9488"),
        ("linear_probe_nested_cv", "Direct Probe (Nested)", "#D97706"),
        ("abmil_3seed_raw", "ABMIL (3-seed raw)", "#DC2626"),
        ("image_pca_7d", "Image-PCA 7D", "#94A3B8"),
    ]
    for ei, (ek, elbl) in enumerate(eps_s3):
        gx = ax + 14 + ei * 99
        for mi, (mk, _, col) in enumerate(mod_bars):
            v_t = s3[ek]["models"][mk]["tcga"]["auroc"]
            v_c = s3[ek]["models"][mk]["cptac"]["auroc"]
            bx = gx + mi * 17
            bh = ((max(0.4, v_t) - 0.4) / 0.62) * ah
            s.append(f'<rect x="{bx}" y="{ay+ah-bh:.1f}" width="14" height="{bh:.1f}" rx="2" fill="{col}" fill-opacity="0.85"/>')
            yc_pt = ay + ah - ((max(0.4, min(1.0, v_c)) - 0.4) / 0.62) * ah
            s.append(f'<polygon points="{bx+7},{yc_pt-4.2:.1f} {bx+11.2},{yc_pt:.1f} {bx+7},{yc_pt+4.2:.1f} {bx+2.8},{yc_pt:.1f}" fill="#FFFFFF" stroke="{col}" stroke-width="1.6"/>')
        s.append(f'<text x="{gx+42}" y="{ay+ah+18}" text-anchor="middle" class="axlbl">{esc(elbl)}</text>')

    # Legend under Panel A
    for mi, (_, mlbl, col) in enumerate(mod_bars):
        lx = ax + (mi % 3) * 195
        ly = ay + ah + 36 + (mi // 3) * 18
        s.append(f'<rect x="{lx}" y="{ly-9}" width="11" height="11" rx="2" fill="{col}"/>')
        s.append(f'<text x="{lx+16}" y="{ly}" class="tick">{esc(mlbl)}</text>')
    s.append(f'<text x="{ax+400}" y="{ay+ah+54}" class="tick" style="font-style:italic">Bars = TCGA OOF • Diamonds = CPTAC-2</text>')

    # ---- Panel B: Complete 24-Model Logit Drift Decomposition (MSI-H) ----
    bx0 = 736
    s.append(f'<text x="{bx0}" y="34" class="ptitle">(B) Inter-Hospital Logit Drift ΔR²_adj(TSS | y): Between-Fold + Within-Fold</text>')
    px, py, pw, ph = bx0 + 188, 64, 522, 355
    s.append(f'<line x1="{px}" y1="{py+ph}" x2="{px+pw}" y2="{py+ph}" stroke="#334155" stroke-width="1.4"/>')
    s.append(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py+ph}" stroke="#334155" stroke-width="1.4"/>')
    for xv in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        xx = px + (xv / 0.55) * pw
        s.append(f'<line x1="{xx:.1f}" y1="{py}" x2="{xx:.1f}" y2="{py+ph}" stroke="#E2E8F0" stroke-width="1"/>')
        s.append(f'<text x="{xx:.1f}" y="{py+ph+16}" text-anchor="middle" class="tick">{xv:.1f}</text>')

    drift_models = [
        ("rna_pca_cbm", "RNA-PCA CBM (7.6d)"),
        ("random_coregnet_cbm", "Random CoRegNet CBM"),
        ("coregnet_nested_cv", "CoRegNet CBM (Nested-CV)"),
        ("coregnet_rank_welch", "CoRegNet (Rank-Welch)"),
        ("linear_probe_nested_cv", "Direct Probe (Nested-CV)"),
        ("linear_probe_l2norm_nested", "Direct Probe (L2-Norm)"),
        ("image_pca_100d", "Image-PCA (100D)"),
        ("coregnet_tf_only", "CoRegNet CBM (C=0.25)"),
        ("abmil_3seed_logloss_raw", "ABMIL 3-Seed (Log-Loss)"),
        ("image_pca_7d", "Image-PCA (7D, matched)"),
        ("permuted_rna_seed42", "Permuted-RNA CBM"),
        ("abmil_3seed_raw", "ABMIL 3-Seed (AUROC-ES)"),
        ("meanpool_mlp", "MeanPool-MLP"),
    ]
    dm_all = diag["complete_logit_drift"]["models"]
    for i, (mk, mlbl) in enumerate(drift_models):
        yy = py + 13 + i * 26.8
        row = dm_all[mk]
        dfold = max(0.0, float(row["dR2_fold_given_y_adj"]))
        dwf = max(0.0, float(row["dR2_within_fold_tss_adj"]))
        dtot = float(row["dR2_tss_given_y_adj"])
        w1 = (dfold / 0.55) * pw
        w2 = (dwf / 0.55) * pw
        is_rna = mk in {"rna_pca_cbm", "random_coregnet_cbm", "coregnet_nested_cv", "coregnet_rank_welch", "coregnet_tf_only"}
        c1 = "#1E3A8A" if is_rna else "#EA580C"
        c2 = "#0D9488" if is_rna else "#DC2626"
        s.append(f'<text x="{px-8}" y="{yy+4}" text-anchor="end" class="val" fill="{"#0F766E" if is_rna else "#334155"}">{esc(mlbl)}</text>')
        s.append(f'<rect x="{px+1}" y="{yy-8}" width="{w1:.1f}" height="16" rx="2" fill="{c1}" fill-opacity="0.82"/>')
        s.append(f'<rect x="{px+1+w1:.1f}" y="{yy-8}" width="{w2:.1f}" height="16" rx="2" fill="{c2}" fill-opacity="0.88"/>')
        s.append(f'<text x="{px+w1+w2+7:.1f}" y="{yy+4}" class="tick">{dtot:.3f} (wf={dwf:.3f})</text>')
    s.append(f'<rect x="{px+290}" y="{py+6}" width="11" height="11" rx="2" fill="#1E3A8A"/>')
    s.append(f'<text x="{px+306}" y="{py+15}" class="tick">Between-Fold (RNA)</text>')
    s.append(f'<rect x="{px+415}" y="{py+6}" width="11" height="11" rx="2" fill="#0D9488"/>')
    s.append(f'<text x="{px+431}" y="{py+15}" class="tick">Within-Fold (RNA)</text>')
    s.append(f'<rect x="{px+290}" y="{py+22}" width="11" height="11" rx="2" fill="#EA580C"/>')
    s.append(f'<text x="{px+306}" y="{py+31}" class="tick">Between-Fold (Other)</text>')
    s.append(f'<rect x="{px+415}" y="{py+22}" width="11" height="11" rx="2" fill="#DC2626"/>')
    s.append(f'<text x="{px+431}" y="{py+31}" class="tick">Within-Fold (Other)</text>')
    s.append(f'<text x="{px+pw/2:.1f}" y="{py+ph+38}" text-anchor="middle" class="axlbl">DOF-Adjusted Institutional Variance Share ΔR²_adj(TSS | y) on TCGA (n = 575, 36 Hospitals)</text>')

    # ---- Panel C: Secondary Residual Ablation Shapley Share (MSI-H, 5 Folds) ----
    cy0 = 500
    s.append(f'<text x="26" y="{cy0}" class="ptitle">(C) Secondary Stage 3B Combined Model: Shapley Logit Variance Share (Mean 88.1% TF)</text>')
    cx, cy, cw, ch = 84, cy0 + 30, 595, 360
    s.append(f'<line x1="{cx}" y1="{cy+ch}" x2="{cx+cw}" y2="{cy+ch}" stroke="#334155" stroke-width="1.4"/>')
    s.append(f'<line x1="{cx}" y1="{cy}" x2="{cx}" y2="{cy+ch}" stroke="#334155" stroke-width="1.4"/>')
    for yv in (0, 25, 50, 75, 100):
        yy = cy + ch - (yv / 105.0) * ch
        s.append(f'<line x1="{cx}" y1="{yy:.1f}" x2="{cx+cw}" y2="{yy:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        s.append(f'<text x="{cx-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yv}%</text>')
    y50 = cy + ch - (50.0 / 105.0) * ch

    sh_folds = diag["secondary_residual_ablation"]["shapley_folds"]
    for fl, sf in enumerate(sh_folds):
        tf_p = min(100.0, max(0.0, float(sf["shapley_var_share_reg"]) * 100.0))
        rs_p = max(0.0, 100.0 - tf_p)
        bx = cx + 36 + fl * 110
        htf = (tf_p / 105.0) * ch
        hrs = (rs_p / 105.0) * ch
        s.append(f'<rect x="{bx}" y="{cy+ch-htf:.1f}" width="64" height="{htf:.1f}" rx="4" fill="#1E3A8A"/>')
        if hrs > 1.5:
            s.append(f'<rect x="{bx}" y="{cy+ch-htf-hrs:.1f}" width="64" height="{hrs:.1f}" rx="4" fill="#94A3B8"/>')
        s.append(f'<text x="{bx+32}" y="{cy+ch-htf/2+5:.1f}" text-anchor="middle" class="val" style="fill:#FFFFFF">{tf_p:.1f}%</text>')
        s.append(f'<text x="{bx+32}" y="{cy+ch+20}" text-anchor="middle" class="axlbl">Fold {fl}</text>')
    # Draw 50% threshold line + white-pill badge ON TOP of bars for full legibility
    s.append(f'<line x1="{cx}" y1="{y50:.1f}" x2="{cx+cw}" y2="{y50:.1f}" stroke="#DC2626" stroke-dasharray="6,3" stroke-width="1.8"/>')
    s.append(f'<rect x="{cx+cw-236}" y="{y50-24:.1f}" width="230" height="20" rx="5" fill="#FFFFFF" fill-opacity="0.94" stroke="#FCA5A5" stroke-width="1"/>')
    s.append(f'<text x="{cx+cw-121}" y="{y50-10:.1f}" text-anchor="middle" class="val" style="fill:#DC2626">50% Partial-Explanation Threshold</text>')
    s.append(f'<text x="{cx+cw/2:.1f}" y="{cy+ch+44}" text-anchor="middle" class="tick">Adding residual branch lowers TCGA AUROC (0.799 → 0.762); residual-only = 0.474</text>')

    # ---- Panel D: Measured-RNA Concept Substitution Across Folds 0-4 ----
    dx0 = 736
    s.append(f'<text x="{dx0}" y="{cy0}" class="ptitle">(D) Measured-RNA Concept Substitution &amp; Unweighted Patient Fidelity (Folds 0–4)</text>')
    ex, ey, ew, eh = dx0 + 70, cy0 + 30, 640, 360
    s.append(f'<line x1="{ex}" y1="{ey+eh}" x2="{ex+ew}" y2="{ey+eh}" stroke="#334155" stroke-width="1.4"/>')
    s.append(f'<line x1="{ex}" y1="{ey}" x2="{ex}" y2="{ey+eh}" stroke="#334155" stroke-width="1.4"/>')
    for yv in (0.3, 0.5, 0.7, 0.9):
        yy = ey + eh - ((yv - 0.25) / 0.75) * eh
        s.append(f'<line x1="{ex}" y1="{yy:.1f}" x2="{ex+ew}" y2="{yy:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        s.append(f'<text x="{ex-8}" y="{yy+4:.1f}" text-anchor="end" class="tick">{yv:.1f}</text>')

    subs = diag["measured_rna_substitution_folds"]
    pts_w, pts_u = [], []
    for fl, sb in enumerate(subs):
        he_a = float(sb["he_tf_only_auroc"])
        or_a = float(sb["oracle_full_sub_auroc"])
        wr = float(sb["median_patient_attr_corr"])
        ur = float(sb["median_patient_unweighted_corr"])
        gx = ex + 34 + fl * 122
        h1 = ((he_a - 0.25) / 0.75) * eh
        h2 = ((or_a - 0.25) / 0.75) * eh
        s.append(f'<rect x="{gx}" y="{ey+eh-h1:.1f}" width="32" height="{h1:.1f}" rx="3" fill="#2563EB" fill-opacity="0.75"/>')
        s.append(f'<text x="{gx+16}" y="{ey+eh-h1-5:.1f}" text-anchor="middle" class="tick">{he_a:.2f}</text>')
        s.append(f'<rect x="{gx+36}" y="{ey+eh-h2:.1f}" width="32" height="{h2:.1f}" rx="3" fill="#0D9488" fill-opacity="0.75"/>')
        s.append(f'<text x="{gx+52}" y="{ey+eh-h2-5:.1f}" text-anchor="middle" class="tick">{or_a:.2f}</text>')
        yw = ey + eh - ((wr - 0.25) / 0.75) * eh
        yu = ey + eh - ((ur - 0.25) / 0.75) * eh
        pts_w.append((gx + 34, yw, wr))
        pts_u.append((gx + 34, yu, ur))
        s.append(f'<text x="{gx+34}" y="{ey+eh+20}" text-anchor="middle" class="axlbl">Fold {fl}</text>')

    s.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y,_ in pts_w)}" fill="none" stroke="#EA580C" stroke-width="2.4"/>')
    s.append(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x,y,_ in pts_u)}" fill="none" stroke="#7C3AED" stroke-width="2.4" stroke-dasharray="5,3"/>')
    for x, y, val in pts_w:
        s.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="#EA580C" stroke="#FFFFFF" stroke-width="1.2"/>')
        s.append(f'<text x="{x+7:.1f}" y="{y-4:.1f}" class="val" fill="#C2410C">{val:.2f}</text>')
    for x, y, val in pts_u:
        s.append(f'<rect x="{x-4.5:.1f}" y="{y-4.5:.1f}" width="9" height="9" fill="#7C3AED" stroke="#FFFFFF" stroke-width="1.2"/>')
        s.append(f'<text x="{x+7:.1f}" y="{y+12:.1f}" class="val" fill="#6D28D9">{val:.2f}</text>')

    s.append(f'<rect x="{ex+12}" y="{ey+eh+32}" width="11" height="11" rx="2" fill="#2563EB"/>')
    s.append(f'<text x="{ex+28}" y="{ey+eh+41}" class="tick">H&amp;E AUROC</text>')
    s.append(f'<rect x="{ex+108}" y="{ey+eh+32}" width="11" height="11" rx="2" fill="#0D9488"/>')
    s.append(f'<text x="{ex+124}" y="{ey+eh+41}" class="tick">Measured-RNA Sub.</text>')
    s.append(f'<circle cx="{ex+252}" cy="{ey+eh+37}" r="4.5" fill="#EA580C"/>')
    s.append(f'<text x="{ex+262}" y="{ey+eh+41}" class="tick">Weighted r (0.50)</text>')
    s.append(f'<rect x="{ex+372}" y="{ey+eh+33}" width="9" height="9" fill="#7C3AED"/>')
    s.append(f'<text x="{ex+386}" y="{ey+eh+41}" class="tick">Unweighted r (0.48) • 80% Top-5 Sign (5/5 folds)</text>')

    s.append("</svg>")
    return "\n".join(s), W, H


# ==============================================================================
# GRAPHICAL ABSTRACT (ELSEVIER MLWA 5:2, 100% PURE CoRegNet-COAD CCLE!)
# ==============================================================================
def make_graphical_abstract(d: dict) -> tuple[str, int, int]:
    W, H = 1360, 560
    s = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<defs>",
        '  <linearGradient id="hdr" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0F172A"/><stop offset="100%" stop-color="#1E3A8A"/></linearGradient>',
        '  <marker id="an" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#1E3A8A"/></marker>',
        '  <marker id="at" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#0D9488"/></marker>',
        '  <marker id="ao" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#D97706"/></marker>',
        '  <filter id="sh" x="-4%" y="-4%" width="108%" height="112%"><feDropShadow dx="0" dy="3" stdDeviation="4" flood-color="#0F172A" flood-opacity="0.09"/></filter>',
        "</defs>",
        "<style>",
        "  text { font-family: 'Segoe UI', Arial, Helvetica, sans-serif; fill: #0F172A; }",
        "  .ban  { font-size: 20px; font-weight: 800; fill: #FFFFFF; }",
        "  .bsub { font-size: 13px; fill: #CBD5E1; }",
        "  .chdr { font-size: 16px; font-weight: 800; }",
        "  .ct   { font-size: 14px; font-weight: 700; }",
        "  .cs   { font-size: 12.2px; fill: #334155; }",
        "  .bdg  { font-size: 12px; font-weight: 700; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#F8FAFC"/>',
        f'<rect x="0" y="0" width="{W}" height="68" fill="url(#hdr)"/>',
        '<text x="28" y="30" class="ban">Privileged CoRegNet-COAD Supervision for H&amp;E Whole-Slide Classification</text>',
        '<text x="28" y="52" class="bsub">Pure CCLE Cooperative GRN (Zero Patient Overlap)  •  Composition-Adjusted Regulons  •  6 DNA/Pathology Endpoints &amp; Logit Stability</text>',
    ]

    def card(x, y, w, h, fill="#FFFFFF", stroke="#CBD5E1", sw=1.6, rx=12, sh=True):
        flt = ' filter="url(#sh)"' if sh else ""
        s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{flt}/>')

    # Column 1: Stage 1-2 CoRegNet-COAD (CCLE)
    c1x, c1y, c1w, c1h = 24, 86, 404, 450
    card(c1x, c1y, c1w, c1h, stroke="#0D9488", sw=2.0)
    s.append(f'<rect x="{c1x}" y="{c1y}" width="{c1w}" height="42" rx="12" fill="#0D9488" fill-opacity="0.13"/>')
    s.append(f'<text x="{c1x+16}" y="{c1y+27}" class="chdr" style="fill:#0F766E">1. Train-Only CoRegNet-COAD (CCLE)</text>')

    card(c1x+16, c1y+56, 372, 118, fill="#FAF5FF", stroke="#8B5CF6", sw=1.4, sh=False)
    s.append(f'<text x="{c1x+202}" y="{c1y+82}" text-anchor="middle" class="ct" style="fill:#5B21B6">Pure Epithelial GRN + Welch Influence (N=1)</text>')
    s.append(f'<text x="{c1x+30}" y="{c1y+106}" class="cs">• 74 CCLE CRC lines (0 TCGA/CPTAC overlap, 0 TME)</text>')
    s.append(f'<text x="{c1x+30}" y="{c1y+127}" class="cs">• 25,496 edges (52.1% +1 / 47.9% −1), 2,840 TF–TF pairs</text>')
    s.append(f'<text x="{c1x+30}" y="{c1y+148}" class="cs">• Cross-cohort matrix r = 0.968 (beats 50-seed null 6/6)</text>')

    card(c1x+16, c1y+190, 372, 240, fill="#F0FDFA", stroke="#0D9488", sw=1.5, sh=False)
    s.append(f'<text x="{c1x+202}" y="{c1y+218}" text-anchor="middle" class="ct" style="fill:#0F766E">Stage 2: Beats Composition &amp; Random Nulls</text>')
    s.append(f'<text x="{c1x+30}" y="{c1y+246}" class="cs">• 56/100 TFs pass BOTH Ridge &amp; GBDT (1,000 perms)</text>')
    s.append(f'<text x="{c1x+30}" y="{c1y+268}" class="cs">• TCGA OOF r = 0.461 | r_partial = 0.368</text>')
    s.append(f'<text x="{c1x+30}" y="{c1y+290}" class="cs">• CPTAC-2 external r = 0.518 (97/100 CI &gt; 0)</text>')
    s.append(f'<text x="{c1x+30}" y="{c1y+312}" class="cs">• Co-regulator pairs: 32/73 BOTH (CPTAC r = 0.483)</text>')
    s.append(f'<rect x="{c1x+28}" y="{c1y+330}" width="348" height="84" rx="8" fill="#FFFFFF" stroke="#0D9488" stroke-width="1.2"/>')
    s.append(f'<text x="{c1x+202}" y="{c1y+352}" text-anchor="middle" class="bdg" style="fill:#0F766E">Outperforms Matched Random Controls:</text>')
    s.append(f'<text x="{c1x+202}" y="{c1y+374}" text-anchor="middle" class="cs">Std Random: 41/100 BOTH | CPTAC r = 0.263</text>')
    s.append(f'<text x="{c1x+202}" y="{c1y+396}" text-anchor="middle" class="cs">R²_null-Matched Rand: 43/100 | CPTAC r = 0.329</text>')

    # Column 2: Stage 3 Unified Classification & Logit Drift
    c2x, c2y, c2w = 472, 86, 420
    card(c2x, c2y, c2w, 224, stroke="#1E3A8A", sw=2.0)
    s.append(f'<rect x="{c2x}" y="{c2y}" width="{c2w}" height="42" rx="12" fill="#1E3A8A" fill-opacity="0.11"/>')
    s.append(f'<text x="{c2x+16}" y="{c2y+27}" class="chdr" style="fill:#1E3A8A">2A. H&amp;E-Only CBM Across 6 Endpoints</text>')
    s.append(f'<text x="{c2x+20}" y="{c2y+68}" class="ct">MSI-H: TCGA 0.799 (0.806 nested) / CPTAC 0.928</text>')
    s.append(f'<text x="{c2x+20}" y="{c2y+92}" class="cs">• TP53_mut: 0.734 / 0.694 (beats Probes 0.651, ABMIL 0.673)</text>')
    s.append(f'<text x="{c2x+20}" y="{c2y+114}" class="cs">• BRAF_mut: 0.769 / 0.815 (beats Probe 0.612 / 0.667)</text>')
    s.append(f'<text x="{c2x+20}" y="{c2y+136}" class="cs">• Image-PCA 7D collapses (0.440 MSI / 0.503 BRAF)</text>')
    s.append(f'<text x="{c2x+20}" y="{c2y+158}" class="cs">• Permuted-RNA collapses (0.585 MSI / 0.558 TP53)</text>')
    s.append(f'<rect x="{c2x+18}" y="{c2y+172}" width="384" height="36" rx="7" fill="#EFF6FF" stroke="#3B82F6"/>')
    s.append(f'<text x="{c2x+210}" y="{c2y+195}" text-anchor="middle" class="bdg" style="fill:#1E3A8A">Strict H&amp;E-Only Inference — Zero Test RNA Required</text>')

    c2by = c2y + 240
    card(c2x, c2by, c2w, 210, stroke="#D97706", sw=2.0)
    s.append(f'<rect x="{c2x}" y="{c2by}" width="{c2w}" height="42" rx="12" fill="#D97706" fill-opacity="0.13"/>')
    s.append(f'<text x="{c2x+16}" y="{c2by+27}" class="chdr" style="fill:#B45309">2B. Complete 24-Model Logit Drift (36 Sites)</text>')
    s.append(f'<text x="{c2x+20}" y="{c2by+68}" class="cs">• RNA-PCA (0.097) &amp; CoRegNet Nested (0.156)</text>')
    s.append(f'<text x="{c2x+20}" y="{c2by+90}" class="cs">  cut total drift vs. ABMIL AUROC (0.419) &amp; MLP (0.475)</text>')
    s.append(f'<text x="{c2x+20}" y="{c2by+114}" class="cs">• Log-Loss ABMIL lowers drift (0.284) yet still trails CBMs</text>')
    s.append(f'<text x="{c2x+20}" y="{c2by+136}" class="cs">• Within-fold hospital drift lowest in RNA CBMs</text>')
    s.append(f'<text x="{c2x+20}" y="{c2by+158}" class="cs">  (0.051–0.098 vs. 0.133–0.156 probes &amp; 0.149–0.340 MIL)</text>')
    s.append(f'<text x="{c2x+20}" y="{c2by+184}" class="bdg" style="fill:#B45309">• Image-PCA 7D (0.402) &amp; Perm. RNA (0.410) stay unstable</text>')

    # Column 3: Verified Biological Output & Fidelity
    c3x, c3y, c3w, c3h = 936, 86, 400, 450
    card(c3x, c3y, c3w, c3h, stroke="#1E3A8A", sw=2.0)
    s.append(f'<rect x="{c3x}" y="{c3y}" width="{c3w}" height="42" rx="12" fill="#10B981" fill-opacity="0.15"/>')
    s.append(f'<text x="{c3x+16}" y="{c3y+27}" class="chdr" style="fill:#047857">3. Interpretable Epithelial CRC Output</text>')

    card(c3x+16, c3y+58, 368, 178, fill="#F8FAFC", stroke="#CBD5E1", sw=1.4, sh=False)
    s.append(f'<text x="{c3x+30}" y="{c3y+82}" class="ct">Stage 2-Verified CRC Epithelial Drivers</text>')
    xm = c3x + 258
    s.append(f'<line x1="{xm}" y1="{c3y+96}" x2="{xm}" y2="{c3y+222}" stroke="#334155" stroke-width="1.3"/>')
    drivers = [
        ("CREB3L1 (r_ext=0.67)", +68, "#DC2626", "5/5"),
        ("CRABP2 (r_ext=0.65)", +54, "#EF4444", "Both"),
        ("KLF5 (r_ext=0.60)", +44, "#F87171", "Both"),
        ("DACH1 (r_part=0.65)", -74, "#1D4ED8", "5/5"),
        ("HNF1A / HNF4A (0.57)", -56, "#3B82F6", "5/5"),
    ]
    for i, (lbl, bw, col, tag) in enumerate(drivers):
        yy = c3y + 109 + i * 24
        s.append(f'<text x="{c3x+28}" y="{yy+4}" class="cs" style="font-size:11.2px;font-weight:600">{esc(lbl)}</text>')
        if bw > 0:
            s.append(f'<rect x="{xm+1.5}" y="{yy-7}" width="{bw}" height="13" rx="3" fill="{col}"/>')
            s.append(f'<text x="{xm+bw+6}" y="{yy+3.5}" class="bdg" style="font-size:10.5px;fill:#B91C1C">{tag}</text>')
        else:
            s.append(f'<rect x="{xm+bw-1.5}" y="{yy-7}" width="{-bw}" height="13" rx="3" fill="{col}"/>')
            s.append(f'<text x="{xm+bw-6}" y="{yy+3.5}" text-anchor="end" class="bdg" style="font-size:10.5px;fill:#1D4ED8">{tag}</text>')

    card(c3x+16, c3y+252, 368, 180, fill="#EFF6FF", stroke="#3B82F6", sw=1.4, sh=False)
    s.append(f'<text x="{c3x+30}" y="{c3y+278}" class="ct" style="fill:#1E3A8A">Concept Fidelity &amp; Integrity Audit</text>')
    s.append(f'<rect x="{c3x+30}" y="{c3y+292}" width="298" height="20" rx="4" fill="#1E3A8A"/>')
    s.append(f'<rect x="{c3x+330}" y="{c3y+292}" width="40" height="20" rx="4" fill="#94A3B8"/>')
    s.append(f'<text x="{c3x+179}" y="{c3y+306}" text-anchor="middle" class="bdg" style="fill:#FFFFFF">88.1% Shapley TF Share (5/5 Folds)</text>')
    s.append(f'<text x="{c3x+30}" y="{c3y+338}" class="cs">✓ 10/10 top MSI drivers transfer to CPTAC-2 RNA</text>')
    s.append(f'<text x="{c3x+30}" y="{c3y+360}" class="cs">✓ 80.0% top-5 driver sign concordance (5/5 folds)</text>')
    s.append(f'<text x="{c3x+30}" y="{c3y+382}" class="cs">✓ Unweighted patient RNA r = 0.37–0.56</text>')
    s.append(f'<text x="{c3x+30}" y="{c3y+410}" class="bdg" style="fill:#047857">TCGA (N = 609, 37 sites) → CPTAC-2 (N = 106)</text>')

    # Arrows between columns
    s.append(f'<path d="M{c1x+c1w},{c1y+220} L448,{c1y+220} L448,{c2y+112} L{c2x-4},{c2y+112}" fill="none" stroke="#1E3A8A" stroke-width="3.0" marker-end="url(#an)"/>')
    s.append(f'<path d="M448,{c1y+220} L448,{c2by+105} L{c2x-4},{c2by+105}" fill="none" stroke="#D97706" stroke-width="3.0" marker-end="url(#ao)"/>')
    s.append(f'<line x1="{c2x+c2w}" y1="{c2y+112}" x2="{c3x-4}" y2="{c2y+112}" stroke="#1E3A8A" stroke-width="3.0" marker-end="url(#an)"/>')
    s.append(f'<line x1="{c2x+c2w}" y1="{c2by+105}" x2="{c3x-4}" y2="{c2by+105}" stroke="#D97706" stroke-width="3.0" marker-end="url(#ao)"/>')

    s.append("</svg>")
    return "\n".join(s), W, H


def main() -> None:
    d = json.loads((V7_DIR / "coregnet_ccle_v7_master.json").read_text(encoding="utf-8"))
    print("Generating all 6 pure CoRegNet-COAD (CCLE) v7 publication figures...")
    subprocess.run(["python", str(ROOT / "scripts/00_plot_method_figure.py")], cwd=str(ROOT), check=True)
    for stem, fn in [
        ("figS1_cohorts_and_splits", make_figS1),
        ("fig2_stage1_fair_benchmark", make_fig2),
        ("fig3_stage2_composition_disentanglement", make_fig3),
        ("fig4_stage3_cbm_and_fidelity", make_fig4),
        ("graphical_abstract_mlwa", make_graphical_abstract),
    ]:
        svg, w, h = fn(d)
        export_svg(svg, stem, w, h)
    print("ALL 6 FIGURES GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
