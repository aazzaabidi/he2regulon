"""Generate an Elsevier MLWA Graphical Abstract (exact 5:2 ratio, 1600x640 -> 3200x1280 @ 2x / 300 DPI).

Designed specifically to Elsevier's Graphical Abstract guidelines:
  - Ultra-clean 3-column visual narrative readable in 5 seconds (no dense equations!)
  - Highlights: (1) Privileged RNA -> 100 Verified Regulons Beyond Cell Counting,
    (2) Regulon-Governed H&E-Only Classifier + Post-Hoc Shortcut Audit,
    (3) Clinical Output (H&E Only, Zero RNA: Prediction + Why + Trust Flag).
"""

from __future__ import annotations

import subprocess
from pathlib import Path


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_svg() -> str:
    W, H = 1360, 560
    s: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<defs>",
        '  <linearGradient id="bg-grad" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#F8FAFC"/><stop offset="100%" stop-color="#FFFFFF"/></linearGradient>',
        '  <linearGradient id="hdr-grad" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0F172A"/><stop offset="100%" stop-color="#1E3A8A"/></linearGradient>',
        '  <marker id="arr-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#0D9488"/></marker>',
        '  <marker id="arr-navy" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#1E3A8A"/></marker>',
        '  <marker id="arr-orange" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#D97706"/></marker>',
        '  <marker id="arr-purple" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#7C3AED"/></marker>',
        '  <filter id="sh" x="-5%" y="-5%" width="110%" height="115%"><feDropShadow dx="0" dy="3" stdDeviation="4" flood-color="#0F172A" flood-opacity="0.09"/></filter>',
        "</defs>",
        "<style>",
        "  text { font-family: 'Segoe UI', Arial, Helvetica, sans-serif; fill: #0F172A; }",
        "  .banner { font-size: 19px; font-weight: 800; fill: #FFFFFF; }",
        "  .bannersub { font-size: 12px; fill: #CBD5E1; font-weight: 500; }",
        "  .colhdr { font-size: 14.5px; font-weight: 800; }",
        "  .cardt { font-size: 13px; font-weight: 700; }",
        "  .cards { font-size: 11px; fill: #475569; }",
        "  .badge { font-size: 10.5px; font-weight: 700; }",
        "  .tiny { font-size: 10px; fill: #334155; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="url(#bg-grad)"/>',
        # Top clean dark banner
        f'<rect x="0" y="0" width="{W}" height="64" fill="url(#hdr-grad)"/>',
        '<text x="28" y="29" class="banner">Privileged Transcriptomic Supervision for H&amp;E Whole-Slide Classification</text>',
        '<text x="28" y="49" class="bannersub">Inter-Hospital Logit Stability  •  Composition-Adjusted Diagnostics  •  H&amp;E-Only External Transfer (TCGA → CPTAC-2)</text>',
    ]

    def card(x, y, w, h, fill="#FFFFFF", stroke="#CBD5E1", sw=1.5, rx=12, sh=True):
        flt = ' filter="url(#sh)"' if sh else ""
        s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{flt}/>')

    def icon_he(x, y, w=54, h=46):
        s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="#F5D0FE" stroke="#A21CAF" stroke-width="1.4"/>')
        for rx_f, ry_f, rad, col in [(0.24, 0.30, 6.5, "#C026D3"), (0.64, 0.28, 7.2, "#9333EA"), (0.45, 0.65, 7.5, "#A855F7"), (0.76, 0.72, 5.5, "#C026D3"), (0.22, 0.74, 5.2, "#7E22CE")]:
            s.append(f'<circle cx="{x+w*rx_f:.1f}" cy="{y+h*ry_f:.1f}" r="{rad}" fill="{col}" fill-opacity="0.55"/>')
            s.append(f'<circle cx="{x+w*rx_f:.1f}" cy="{y+h*ry_f:.1f}" r="{rad*0.42:.1f}" fill="#581C87" fill-opacity="0.78"/>')

    def icon_rna_grn(x, y):
        # Matrix + small network
        cols = ["#3B82F6", "#93C5FD", "#FCA5A5", "#EF4444", "#E2E8F0"]
        for r in range(4):
            for c in range(3):
                s.append(f'<rect x="{x+c*9}" y="{y+r*9+4}" width="8" height="8" rx="1.2" fill="{cols[(r*3+c)%5]}"/>')
        # Network
        nx0 = x + 36
        pts = [(nx0+12, y+8, "#0D9488"), (nx0+2, y+22, "#2563EB"), (nx0+22, y+22, "#7C3AED"), (nx0+12, y+36, "#F59E0B")]
        for a, b in [(0,1),(0,2),(1,3),(2,3),(0,3)]:
            s.append(f'<line x1="{pts[a][0]}" y1="{pts[a][1]}" x2="{pts[b][0]}" y2="{pts[b][1]}" stroke="#64748B" stroke-width="1.4"/>')
        for px, py, col in pts:
            s.append(f'<circle cx="{px}" cy="{py}" r="4.2" fill="{col}" stroke="#FFFFFF" stroke-width="1"/>')

    # =========================================================================
    # COLUMN 1 (LEFT): PRIVILEGED TRAINING & COMPOSITION GATE
    # =========================================================================
    c1x, c1y, c1w, c1h = 24, 84, 372, 452
    card(c1x, c1y, c1w, c1h, fill="#FFFFFF", stroke="#0D9488", sw=1.8, rx=14)
    s.append(f'<rect x="{c1x}" y="{c1y}" width="{c1w}" height="40" rx="14" fill="#0D9488" fill-opacity="0.12"/>')
    s.append(f'<line x1="{c1x}" y1="{c1y+40}" x2="{c1x+c1w}" y2="{c1y+40}" stroke="#99F6E4" stroke-width="1.2"/>')
    s.append(f'<text x="{c1x+18}" y="{c1y+26}" class="colhdr" style="fill:#0F766E">1. Training Only: Verified Regulon Space</text>')

    # Inputs row (H&E + RNA)
    card(c1x + 18, c1y + 56, 152, 102, fill="#FAF5FF", stroke="#C084FC", sw=1.2, rx=10, sh=False)
    icon_he(c1x + 67, c1y + 66)
    s.append(f'<text x="{c1x+94}" y="{c1y+130}" text-anchor="middle" class="cardt">H&amp;E Slides</text>')
    s.append(f'<text x="{c1x+94}" y="{c1y+146}" text-anchor="middle" class="cards">TCGA-CRC (N = 609)</text>')

    s.append(f'<text x="{c1x+186}" y="{c1y+112}" text-anchor="middle" class="colhdr" style="fill:#64748B">+</text>')

    card(c1x + 202, c1y + 56, 152, 102, fill="#F5F3FF", stroke="#8B5CF6", sw=1.3, rx=10, sh=False)
    icon_rna_grn(c1x + 247, c1y + 66)
    s.append(f'<text x="{c1x+278}" y="{c1y+130}" text-anchor="middle" class="cardt">Privileged RNA</text>')
    s.append(f'<text x="{c1x+278}" y="{c1y+146}" text-anchor="middle" class="cards">CollecTRI (rank-ULM)</text>')

    # Down arrow to 100 Regulons box
    s.append(f'<line x1="{c1x+186}" y1="{c1y+162}" x2="{c1x+186}" y2="{c1y+190}" stroke="#7C3AED" stroke-width="2.6" stroke-dasharray="5,3" marker-end="url(#arr-purple)"/>')

    # 100 TF Regulons + 20 Modules Pill Card
    card(c1x + 18, c1y + 194, 336, 98, fill="#F8FAFC", stroke="#475569", sw=1.5, rx=10, sh=False)
    s.append(f'<text x="{c1x+186}" y="{c1y+217}" text-anchor="middle" class="cardt">100 TF Regulons  →  20 Biological Modules</text>')
    bar_cols = ["#2563EB", "#3B82F6", "#0D9488", "#14B8A6", "#F97316", "#FB923C", "#7C3AED", "#A855F7", "#0EA5E9", "#EF4444"]
    for i, col in enumerate(bar_cols):
        s.append(f'<rect x="{c1x+36+i*30.2:.1f}" y="{c1y+229}" width="26.5" height="20" rx="4" fill="{col}"/>')
    s.append(f'<text x="{c1x+186}" y="{c1y+268}" text-anchor="middle" class="cards">IRF1/STAT1 • MYC/E2F1 • HNF4A/CDX2 • CTNNB1 • SMAD3</text>')
    s.append(f'<text x="{c1x+186}" y="{c1y+283}" text-anchor="middle" class="tiny" style="fill:#6D28D9;font-weight:700">Single-sample rank-ULM halves TCGA→CPTAC shift (r = 0.892)</text>')

    # Down arrow to Go/No-Go Composition Gate
    s.append(f'<line x1="{c1x+186}" y1="{c1y+294}" x2="{c1x+186}" y2="{c1y+322}" stroke="#0D9488" stroke-width="2.6" marker-end="url(#arr-teal)"/>')

    # Composition Go/No-Go Gate Card
    card(c1x + 18, c1y + 326, 336, 108, fill="#F0FDFA", stroke="#0D9488", sw=1.6, rx=10, sh=False)
    # Green check badge
    s.append(f'<circle cx="{c1x+42}" cy="{c1y+352}" r="11" fill="#0D9488"/>')
    s.append(f'<polyline points="{c1x+37},{c1y+352} {c1x+40.5},{c1y+355.5} {c1x+47.5},{c1y+347.5}" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>')
    s.append(f'<text x="{c1x+62}" y="{c1y+357}" class="cardt" style="fill:#0F766E">Composition Go/No-Go Gate</text>')
    s.append(f'<text x="{c1x+30}" y="{c1y+382}" class="cards" style="font-size:10.4px">• Beats Ridge &amp; GBDT composition nulls (46/100 TFs, q &lt; 0.05)</text>')
    s.append(f'<text x="{c1x+30}" y="{c1y+400}" class="cards" style="font-size:10.4px">• Controlled for anatomical site &amp; matched-composition pairs</text>')
    s.append(f'<text x="{c1x+30}" y="{c1y+418}" class="cards" style="font-size:10.4px">• Benchmarked vs. matched random regulons (per-TF filter)</text>')

    # =========================================================================
    # COLUMN 2 (CENTER): TWO TRUSTWORTHY MODES (GOVERN + AUDIT)
    # =========================================================================
    c2x, c2y, c2w = 456, 84, 444

    # Upper Mode A: Ante-Hoc Regulon-Governed Classifier (Primary!)
    card(c2x, c2y, c2w, 232, fill="#FFFFFF", stroke="#1E3A8A", sw=2.0, rx=14)
    s.append(f'<rect x="{c2x}" y="{c2y}" width="{c2w}" height="40" rx="14" fill="#1E3A8A" fill-opacity="0.10"/>')
    s.append(f'<line x1="{c2x}" y1="{c2y+40}" x2="{c2x+c2w}" y2="{c2y+40}" stroke="#BFDBFE" stroke-width="1.2"/>')
    s.append(f'<text x="{c2x+18}" y="{c2y+26}" class="colhdr" style="fill:#1E3A8A">2A. Regulon-Governed Classifier (H&amp;E Only)</text>')

    # Clean visual flow inside 2A: H&E -> Bottleneck -> Linear Head
    card(c2x + 18, c2y + 58, 92, 96, fill="#FAF5FF", stroke="#C084FC", sw=1.2, rx=9, sh=False)
    icon_he(c2x + 37, c2y + 68)
    s.append(f'<text x="{c2x+64}" y="{c2y+131}" text-anchor="middle" class="badge">H&amp;E Only</text>')
    s.append(f'<text x="{c2x+64}" y="{c2y+145}" text-anchor="middle" class="tiny" style="fill:#10B981;font-weight:700">Zero RNA!</text>')

    s.append(f'<line x1="{c2x+112}" y1="{c2y+106}" x2="{c2x+134}" y2="{c2y+106}" stroke="#1E3A8A" stroke-width="2.4" marker-end="url(#arr-navy)"/>')

    card(c2x + 138, c2y + 58, 134, 96, fill="#EFF6FF", stroke="#2563EB", sw=1.6, rx=9, sh=False)
    s.append(f'<text x="{c2x+205}" y="{c2y+84}" text-anchor="middle" class="cardt" style="fill:#1E3A8A">Verified TF</text>')
    s.append(f'<text x="{c2x+205}" y="{c2y+101}" text-anchor="middle" class="cardt" style="fill:#1E3A8A">Bottleneck</text>')
    s.append(f'<text x="{c2x+205}" y="{c2y+122}" text-anchor="middle" class="tiny">Active TFs (r &gt; 0.30)</text>')
    s.append(f'<text x="{c2x+205}" y="{c2y+138}" text-anchor="middle" class="tiny">Cross-Fitted Predictions</text>')

    s.append(f'<line x1="{c2x+274}" y1="{c2y+106}" x2="{c2x+296}" y2="{c2y+106}" stroke="#1E3A8A" stroke-width="2.4" marker-end="url(#arr-navy)"/>')

    card(c2x + 300, c2y + 58, 126, 96, fill="#1E3A8A", stroke="#1E3A8A", sw=1.5, rx=9, sh=False)
    s.append(f'<text x="{c2x+363}" y="{c2y+88}" text-anchor="middle" class="cardt" style="fill:#FFFFFF">Linear Decision</text>')
    s.append(f'<text x="{c2x+363}" y="{c2y+109}" text-anchor="middle" class="badge" style="fill:#BFDBFE">Ŷ = W · R̂</text>')
    s.append(f'<text x="{c2x+363}" y="{c2y+132}" text-anchor="middle" class="tiny" style="fill:#E2E8F0">+ Optional Constrained</text>')
    s.append(f'<text x="{c2x+363}" y="{c2y+144}" text-anchor="middle" class="tiny" style="fill:#E2E8F0">Residual Extension</text>')

    # Fidelity verification footer pill inside 2A
    s.append(f'<rect x="{c2x+18}" y="{c2y+168}" width="408" height="48" rx="8" fill="#F1F5F9" stroke="#CBD5E1" stroke-width="1"/>')
    s.append(f'<text x="{c2x+222}" y="{c2y+188}" text-anchor="middle" class="badge" style="fill:#1E3A8A">Concept-Level Control &amp; Fidelity Checks:</text>')
    s.append(f'<text x="{c2x+222}" y="{c2y+206}" text-anchor="middle" class="cards" style="font-size:10.2px">Measured-RNA Sub.  •  RNA-Isolation Controls  •  96.2% TF Share</text>')

    # Lower Mode B: Post-Hoc Calibrated Shortcut Audit
    c2by = c2y + 252
    card(c2x, c2by, c2w, 200, fill="#FFFFFF", stroke="#D97706", sw=1.8, rx=14)
    s.append(f'<rect x="{c2x}" y="{c2by}" width="{c2w}" height="40" rx="14" fill="#D97706" fill-opacity="0.12"/>')
    s.append(f'<line x1="{c2x}" y1="{c2by+40}" x2="{c2x+c2w}" y2="{c2by+40}" stroke="#FDE68A" stroke-width="1.2"/>')
    s.append(f'<text x="{c2x+18}" y="{c2by+26}" class="colhdr" style="fill:#B45309">2B. Inter-Hospital Drift &amp; Representation Controls</text>')

    card(c2x + 18, c2by + 56, 128, 124, fill="#FFF7ED", stroke="#F59E0B", sw=1.3, rx=9, sh=False)
    s.append(f'<rect x="{c2x+42}" y="{c2by+68}" width="80" height="44" rx="6" fill="#334155"/>')
    s.append(f'<text x="{c2x+82}" y="{c2by+88}" text-anchor="middle" class="badge" style="fill:#FFFFFF">Unified Run</text>')
    s.append(f'<text x="{c2x+82}" y="{c2by+103}" text-anchor="middle" class="tiny" style="fill:#CBD5E1">11 Models</text>')
    s.append(f'<text x="{c2x+82}" y="{c2by+132}" text-anchor="middle" class="cardt">36 Hospitals</text>')
    s.append(f'<text x="{c2x+82}" y="{c2by+148}" text-anchor="middle" class="tiny">Direct logit drift</text>')
    s.append(f'<text x="{c2x+82}" y="{c2by+162}" text-anchor="middle" class="tiny">&amp; 6 controls</text>')

    s.append(f'<line x1="{c2x+148}" y1="{c2by+118}" x2="{c2x+170}" y2="{c2by+118}" stroke="#D97706" stroke-width="2.4" marker-end="url(#arr-orange)"/>')

    card(c2x + 174, c2by + 56, 252, 124, fill="#FFFBEB", stroke="#D97706", sw=1.3, rx=9, sh=False)
    s.append(f'<text x="{c2x+190}" y="{c2by+80}" class="cardt" style="fill:#B45309">Isolated Mechanisms (MSI-H)</text>')
    s.append(f'<text x="{c2x+190}" y="{c2by+102}" class="cards">• 3.5× lower adj. site drift vs. ABMIL (0.10 vs. 0.35)</text>')
    s.append(f'<text x="{c2x+190}" y="{c2by+122}" class="cards">• +0.079 CPTAC-2 vs. nested-CV H&amp;E probe</text>')
    s.append(f'<text x="{c2x+190}" y="{c2by+142}" class="cards">• Random-regulon &amp; RNA-PCA match accuracy</text>')
    s.append(f'<text x="{c2x+190}" y="{c2by+162}" class="cards">• Permuted RNA collapses (0.55 / 0.70)</text>')

    # Connecting arrows from Col 1 -> Col 2
    s.append(f'<path d="M{c1x+c1w},{c1y+240} L426,{c1y+240} L426,{c2y+106} L{c2x-4},{c2y+106}" fill="none" stroke="#1E3A8A" stroke-width="3.0" marker-end="url(#arr-navy)"/>')
    s.append(f'<path d="M426,{c1y+240} L426,{c2by+118} L{c2x-4},{c2by+118}" fill="none" stroke="#D97706" stroke-width="3.0" marker-end="url(#arr-orange)"/>')

    # =========================================================================
    # COLUMN 3 (RIGHT): CLINICAL OUTPUT — UNSEEN PATIENT (H&E ONLY)
    # =========================================================================
    c3x, c3y, c3w, c3h = 954, 84, 382, 452
    card(c3x, c3y, c3w, c3h, fill="#FFFFFF", stroke="#1E3A8A", sw=1.8, rx=14)
    s.append(f'<rect x="{c3x}" y="{c3y}" width="{c3w}" height="40" rx="14" fill="#10B981" fill-opacity="0.14"/>')
    s.append(f'<line x1="{c3x}" y1="{c3y+40}" x2="{c3x+c3w}" y2="{c3y+40}" stroke="#A7F3D0" stroke-width="1.2"/>')
    s.append(f'<text x="{c3x+18}" y="{c3y+26}" class="colhdr" style="fill:#047857">3. External H&amp;E-Only Output (CPTAC-2, No RNA)</text>')

    # Output 1: Prediction badge
    card(c3x + 18, c3y + 56, 346, 74, fill="#ECFDF5", stroke="#10B981", sw=1.5, rx=10, sh=False)
    s.append(f'<text x="{c3x+34}" y="{c3y+80}" class="cards" style="font-weight:700;fill:#065F46">PATIENT PREDICTION (H&amp;E SLIDE ONLY)</text>')
    s.append(f'<text x="{c3x+34}" y="{c3y+108}" style="font-size:18px;font-weight:800;fill:#047857">MSI-H Positive  (p = 0.89)</text>')
    s.append(f'<rect x="{c3x+262}" y="{c3y+86}" width="88" height="26" rx="13" fill="#047857"/>')
    s.append(f'<text x="{c3x+306}" y="{c3y+103}" text-anchor="middle" class="badge" style="fill:#FFFFFF">Zero RNA</text>')

    # Output 2: Per-Patient TF / Module Explanation Bar Chart
    card(c3x + 18, c3y + 144, 346, 178, fill="#F8FAFC", stroke="#CBD5E1", sw=1.3, rx=10, sh=False)
    s.append(f'<text x="{c3x+32}" y="{c3y+168}" class="cardt">Why? Verified TF / Module Drivers <tspan font-size="9.5" font-weight="500" fill="#64748B">(Illustrative)</tspan></text>')
    xm = c3x + 242
    s.append(f'<line x1="{xm}" y1="{c3y+182}" x2="{xm}" y2="{c3y+308}" stroke="#334155" stroke-width="1.3"/>')
    drivers = [
        ("IRF1 / STAT1 (Immune)", +76, "#DC2626", "+1.6"),
        ("E2F1 / MYC (Prolif.)", +48, "#EF4444", "+0.9"),
        ("DDIT3 (ER Stress)", +32, "#F87171", "+0.6"),
        ("HNF4A / 1A (Lineage)", -56, "#2563EB", "−1.2"),
        ("NR1H4 / PPARA", -42, "#3B82F6", "−0.9"),
    ]
    for i, (lbl, bw_v, col, val_s) in enumerate(drivers):
        yy = c3y + 194 + i * 24
        s.append(f'<text x="{c3x+32}" y="{yy+4}" class="tiny" style="font-weight:600">{esc(lbl)}</text>')
        if bw_v >= 0:
            s.append(f'<rect x="{xm+1.5}" y="{yy-7}" width="{bw_v}" height="13" rx="3" fill="{col}" fill-opacity="0.88"/>')
            s.append(f'<text x="{xm+bw_v+6}" y="{yy+3.5}" class="tiny" style="font-weight:700;fill:#B91C1C">{val_s}</text>')
        else:
            s.append(f'<rect x="{xm+bw_v-1.5}" y="{yy-7}" width="{-bw_v}" height="13" rx="3" fill="{col}" fill-opacity="0.88"/>')
            s.append(f'<text x="{xm+bw_v-6}" y="{yy+3.5}" text-anchor="end" class="tiny" style="font-weight:700;fill:#1D4ED8">{val_s}</text>')

    # Output 3: Trust & Audit Verdict Bar
    card(c3x + 18, c3y + 336, 346, 98, fill="#EFF6FF", stroke="#3B82F6", sw=1.4, rx=10, sh=False)
    s.append(f'<text x="{c3x+34}" y="{c3y+360}" class="cardt" style="fill:#1E3A8A">Trustworthiness &amp; Integrity Summary</text>')
    # Stacked proportion bar (96.2% TF Biology vs 3.8% Residual)
    s.append(f'<rect x="{c3x+34}" y="{c3y+372}" width="290" height="16" rx="4" fill="#1E3A8A"/>')
    s.append(f'<rect x="{c3x+326}" y="{c3y+372}" width="22" height="16" rx="4" fill="#94A3B8"/>')
    s.append(f'<text x="{c3x+179}" y="{c3y+384}" text-anchor="middle" class="tiny" style="fill:#FFFFFF;font-weight:700">96.2% TF Regulon Share (Shapley)</text>')
    s.append(f'<text x="{c3x+337}" y="{c3y+384}" text-anchor="middle" class="tiny" style="fill:#FFFFFF;font-weight:700">4%</text>')
    s.append(f'<text x="{c3x+34}" y="{c3y+408}" class="cards">✓ 3.5× lower adj. site drift  ✓ 5/5 fold H&amp;E driver sign</text>')
    s.append(f'<text x="{c3x+34}" y="{c3y+424}" class="tiny" style="fill:#475569">Evaluated on TCGA-COAD/READ (37 sites) → CPTAC-2 (N = 106)</text>')

    # Arrows from Col 2 -> Col 3
    s.append(f'<line x1="{c2x+c2w}" y1="{c2y+116}" x2="{c3x-4}" y2="{c2y+116}" stroke="#1E3A8A" stroke-width="3.0" marker-end="url(#arr-navy)"/>')
    s.append(f'<line x1="{c2x+c2w}" y1="{c2by+118}" x2="{c3x-4}" y2="{c2by+118}" stroke="#D97706" stroke-width="3.0" marker-end="url(#arr-orange)"/>')

    s.append("</svg>")
    return "\n".join(s)


def export_via_chrome(svg_path: Path, png_path: Path, pdf_path: Path) -> None:
    chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    if not chrome.exists():
        chrome = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

    html_path = svg_path.with_suffix(".html")
    svg_text = svg_path.read_text(encoding="utf-8")
    html_text = f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
@page {{ size: 1360px 560px; margin: 0; }}
html, body {{ margin: 0; padding: 0; width: 1360px; height: 560px; overflow: hidden; background: #fff; }}
svg {{ display: block; width: 1360px; height: 560px; }}
</style></head><body>{svg_text}</body></html>"""
    html_path.write_text(html_text, encoding="utf-8")
    file_url = html_path.resolve().as_uri()

    subprocess.run(
        [
            str(chrome),
            "--headless=new",
            "--disable-gpu",
            "--force-device-scale-factor=2",
            "--window-size=1360,560",
            "--hide-scrollbars",
            f"--screenshot={png_path.resolve()}",
            file_url,
        ],
        check=True,
        capture_output=True,
    )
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
    svg_path = out_dir / "graphical_abstract_mlwa.svg"
    png_path = out_dir / "graphical_abstract_mlwa.png"
    pdf_path = out_dir / "graphical_abstract_mlwa.pdf"

    svg_path.write_text(build_svg(), encoding="utf-8")
    export_via_chrome(svg_path, png_path, pdf_path)
    print(f"Generated Graphical Abstract (SVG): {svg_path} ({svg_path.stat().st_size/1024:.1f} KB)")
    print(f"Generated Graphical Abstract (PNG): {png_path} ({png_path.stat().st_size/1024:.1f} KB)")
    print(f"Generated Graphical Abstract (PDF): {pdf_path} ({pdf_path.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
