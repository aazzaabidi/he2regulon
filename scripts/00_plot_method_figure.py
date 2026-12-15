"""Generate publication-grade Figure 1 (Methods Architecture Diagram) as true Vector SVG,
Native Vector PDF (for Overleaf), and 300-DPI PNG.

100% aligned with the finalized MLWA Methods section (Stages 1-4):
  - Stage 1A: Bulk RNA-seq -> Prior GRN -> Intra-Patient Rank-ULM -> Candidate TF Regulons & 50-Seed Random Nulls
  - Stage 1B: H&E WSI Patches -> Frozen Foundation Model (Patch Bag B_i) -> RNA-Supervised Attention MIL -> Predicted Proxies (R_hat)
  - Core Shared Bottleneck: Reliable TF Regulon Space (R / R_hat), Inner-CV (r > 0.30), Active TFs + 20 Modules
  - Stage 2: Composition-Adjusted Validation Gate (Ridge + GBDT nulls, OOF Delta R^2 / Within-Class r / Matched Pairs, Resolution-Matched ST)
  - Stage 3: Label-Conditioned & Counterfactual Post-Hoc Audit (Global rho_audit + rho_cond | y, site, c; Negative / Counterfactual / Matched-AUROC / Oracle; Visual Errors vs Molecular Discordance)
  - Stage 4: Regulon-Governed Classifier & Zero-Shot Test (Primary Cross-Fitted Linear TF-Only + Measured-RNA Substitution & Bootstrap >90%; Secondary Constrained Residual g_res(B_i); Zero-Shot CPTAC-2)
"""

from __future__ import annotations

import subprocess
from pathlib import Path


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_svg() -> str:
    W, H = 1440, 810
    s: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<defs>",
        # Arrowhead markers (colored)
        '  <marker id="arr-slate" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" fill="#475569"/></marker>',
        '  <marker id="arr-purple" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" fill="#7C3AED"/></marker>',
        '  <marker id="arr-blue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" fill="#2563EB"/></marker>',
        '  <marker id="arr-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" fill="#0D9488"/></marker>',
        '  <marker id="arr-orange" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" fill="#D97706"/></marker>',
        '  <marker id="arr-navy" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" fill="#1E3A8A"/></marker>',
        '  <marker id="arr-gray" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" fill="#64748B"/></marker>',
        '  <filter id="shadow" x="-5%" y="-5%" width="110%" height="115%"><feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0F172A" flood-opacity="0.08"/></filter>',
        "</defs>",
        "<style>",
        "  text { font-family: 'Segoe UI', Arial, Helvetica, sans-serif; fill: #0F172A; }",
        "  .hdr-stage { font-size: 16px; font-weight: 800; }",
        "  .hdr-sub { font-size: 14px; font-weight: 700; fill: #0F172A; }",
        "  .box-t { font-size: 12.2px; font-weight: 700; fill: #0F172A; }",
        "  .box-s { font-size: 10.8px; fill: #334155; }",
        "  .pill { font-size: 11px; font-weight: 700; }",
        "  .small-b { font-size: 10.6px; fill: #1E293B; }",
        "  .footnote { font-size: 12px; font-weight: 700; fill: #0F766E; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
    ]

    # Helpers for sleek icons & cards
    def card(x, y, w, h, fill="#FFFFFF", stroke="#94A3B8", sw=1.4, rx=9, shadow=False):
        flt = ' filter="url(#shadow)"' if shadow else ""
        s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{flt}/>')

    def text_lines(cx, y0, lines, cls="box-t", dy=13, anchor="middle", color=None):
        style_attr = f' style="fill:{color}"' if color else ""
        for i, line in enumerate(lines):
            s.append(f'<text x="{cx}" y="{y0 + i*dy}" text-anchor="{anchor}" class="{cls}"{style_attr}>{esc(line)}</text>')

    # Mini vector icons
    def icon_matrix(x, y):
        cols = ["#3B82F6", "#93C5FD", "#E2E8F0", "#FCA5A5", "#EF4444"]
        pattern = [0, 3, 2, 4, 1, 2, 4, 1, 0, 3, 3, 1, 0, 2, 4, 1]
        for r in range(4):
            for c in range(4):
                s.append(f'<rect x="{x + c*9}" y="{y + r*8}" width="8" height="7" rx="1" fill="{cols[pattern[r*4+c]]}"/>')

    def icon_grn(x, y):
        nodes = [(x+18, y+6, "#0D9488"), (x+6, y+18, "#3B82F6"), (x+30, y+18, "#6366F1"), (x+12, y+30, "#F59E0B"), (x+26, y+30, "#EF4444")]
        edges = [(0, 1), (0, 2), (1, 3), (2, 3), (2, 4), (0, 3)]
        for a, b in edges:
            s.append(f'<line x1="{nodes[a][0]}" y1="{nodes[a][1]}" x2="{nodes[b][0]}" y2="{nodes[b][1]}" stroke="#64748B" stroke-width="1.3"/>')
        for nx, ny, col in nodes:
            s.append(f'<circle cx="{nx}" cy="{ny}" r="4" fill="{col}" stroke="#FFFFFF" stroke-width="1"/>')

    def icon_rank(x, y):
        # Horizontal rank bars + diagonal scatter line
        for i, bw in enumerate([26, 20, 15, 10]):
            s.append(f'<rect x="{x}" y="{y + i*7 + 2}" width="{bw}" height="4.5" rx="1.5" fill="#64748B" fill-opacity="0.75"/>')
        s.append(f'<line x1="{x+30}" y1="{y+28}" x2="{x+52}" y2="{y+4}" stroke="#2563EB" stroke-width="1.8"/>')
        for px, py in [(x+33, y+24), (x+38, y+19), (x+44, y+13), (x+49, y+8)]:
            s.append(f'<circle cx="{px}" cy="{py}" r="2.2" fill="#0D9488"/>')

    def icon_he_patch(x, y, w=38, h=34):
        s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="#F5D0FE" stroke="#A21CAF" stroke-width="1.1"/>')
        blobs = [(0.25, 0.3, 4.5, "#C026D3"), (0.65, 0.28, 5, "#9333EA"), (0.45, 0.62, 5.5, "#A855F7"),
                 (0.75, 0.72, 4, "#C026D3"), (0.22, 0.75, 3.8, "#7E22CE"), (0.55, 0.42, 3.5, "#E879F9")]
        for rx_f, ry_f, rad, col in blobs:
            s.append(f'<circle cx="{x + w*rx_f:.1f}" cy="{y + h*ry_f:.1f}" r="{rad}" fill="{col}" fill-opacity="0.55"/>')
            s.append(f'<circle cx="{x + w*rx_f:.1f}" cy="{y + h*ry_f:.1f}" r="{rad*0.42:.1f}" fill="#581C87" fill-opacity="0.75"/>')

    def icon_frozen_fm(x, y):
        # Snowflake + mini network
        sx, sy = x + 6, y + 8
        for dx, dy in [(0, -6), (5, -3), (5, 3)]:
            s.append(f'<line x1="{sx-dx}" y1="{sy-dy}" x2="{sx+dx}" y2="{sy+dy}" stroke="#0284C7" stroke-width="1.4"/>')
        # 3-layer mini neural net
        lx = [x+20, x+33, x+46]
        ys = [[y+6, y+16, y+26], [y+4, y+12, y+20, y+28], [y+10, y+22]]
        for i in range(2):
            for y1 in ys[i]:
                for y2 in ys[i+1]:
                    s.append(f'<line x1="{lx[i]}" y1="{y1}" x2="{lx[i+1]}" y2="{y2}" stroke="#94A3B8" stroke-width="0.9"/>')
        for i, col in enumerate(["#38BDF8", "#2563EB", "#1E3A8A"]):
            for yy in ys[i]:
                s.append(f'<circle cx="{lx[i]}" cy="{yy}" r="2.7" fill="{col}"/>')

    def icon_attn_grid(x, y):
        cols = ["#1E3A8A", "#2563EB", "#60A5FA", "#FDE047", "#F97316", "#38BDF8"]
        pat = [0, 1, 2, 1, 1, 3, 4, 2, 2, 4, 3, 5, 0, 2, 5, 1]
        for r in range(4):
            for c in range(4):
                s.append(f'<rect x="{x + c*9}" y="{y + r*8}" width="8.5" height="7.5" fill="{cols[pat[r*4+c]]}"/>')
        s.append(f'<rect x="{x}" y="{y}" width="36" height="32" fill="none" stroke="#334155" stroke-width="1"/>')

    def icon_bars(x, y):
        vals = [(14, "#60A5FA"), (26, "#2563EB"), (10, "#93C5FD"), (22, "#7C3AED")]
        s.append(f'<line x1="{x}" y1="{y+30}" x2="{x+40}" y2="{y+30}" stroke="#334155" stroke-width="1.3"/>')
        s.append(f'<line x1="{x}" y1="{y+2}" x2="{x}" y2="{y+30}" stroke="#334155" stroke-width="1.3"/>')
        for i, (bh, col) in enumerate(vals):
            s.append(f'<rect x="{x + 4 + i*9}" y="{y + 30 - bh}" width="6.5" height="{bh}" rx="1" fill="{col}"/>')

    def icon_cells_null(x, y):
        # Cells cluster + small table
        s.append(f'<circle cx="{x+10}" cy="{y+12}" r="7" fill="#DDD6FE" stroke="#7C3AED" stroke-width="1.2"/>')
        s.append(f'<circle cx="{x+10}" cy="{y+12}" r="3" fill="#6D28D9"/>')
        s.append(f'<circle cx="{x+24}" cy="{y+10}" r="5.5" fill="#BAE6FD" stroke="#0284C7" stroke-width="1.2"/>')
        s.append(f'<circle cx="{x+24}" cy="{y+10}" r="2.2" fill="#0369A1"/>')
        s.append(f'<circle cx="{x+17}" cy="{y+25}" r="6" fill="#FECDD3" stroke="#E11D48" stroke-width="1.2"/>')
        s.append(f'<circle cx="{x+17}" cy="{y+25}" r="2.5" fill="#BE123C"/>')
        s.append(f'<text x="{x+37}" y="{y+21}" class="box-t" fill="#64748B">+</text>')
        icon_matrix(x + 48, y + 1)

    def icon_r2_chart(x, y):
        s.append(f'<line x1="{x}" y1="{y+30}" x2="{x+38}" y2="{y+30}" stroke="#334155" stroke-width="1.3"/>')
        s.append(f'<line x1="{x}" y1="{y+2}" x2="{x}" y2="{y+30}" stroke="#334155" stroke-width="1.3"/>')
        s.append(f'<rect x="{x+5}" y="{y+18}" width="8" height="12" fill="#94A3B8"/>')
        s.append(f'<rect x="{x+16}" y="{y+14}" width="8" height="16" fill="#F59E0B"/>')
        s.append(f'<rect x="{x+27}" y="{y+5}" width="8" height="25" fill="#0D9488"/>')
        s.append(f'<text x="{x+46}" y="{y+14}" class="pill" fill="#0F766E">ΔR²</text>')
        s.append(f'<polyline points="{x+45},{y+27} {x+55},{y+22} {x+63},{y+25} {x+74},{y+16}" fill="none" stroke="#0D9488" stroke-width="2"/>')

    def icon_spatial(x, y):
        icon_he_patch(x, y, 36, 32)
        # Spatial dots grid overlay + magnifier
        for r in range(3):
            for c in range(3):
                col = ["#0D9488", "#F59E0B", "#EC4899"][(r + c) % 3]
                s.append(f'<circle cx="{x+8+c*10}" cy="{y+7+r*9}" r="2.3" fill="{col}" stroke="#FFFFFF" stroke-width="0.6"/>')
        s.append(f'<circle cx="{x+52}" cy="{y+13}" r="9" fill="#F0FDFA" stroke="#0F766E" stroke-width="1.8"/>')
        s.append(f'<circle cx="{x+50}" cy="{y+11}" r="2.2" fill="#0D9488"/>')
        s.append(f'<circle cx="{x+55}" cy="{y+15}" r="2.2" fill="#EC4899"/>')
        s.append(f'<line x1="{x+58.5}" y1="{y+19.5}" x2="{x+65}" y2="{y+26}" stroke="#0F766E" stroke-width="2.6" stroke-linecap="round"/>')

    def icon_audit_scatter(x, y):
        s.append(f'<line x1="{x}" y1="{y+30}" x2="{x+34}" y2="{y+30}" stroke="#475569" stroke-width="1.2"/>')
        s.append(f'<line x1="{x}" y1="{y+2}" x2="{x}" y2="{y+30}" stroke="#475569" stroke-width="1.2"/>')
        s.append(f'<line x1="{x+3}" y1="{y+27}" x2="{x+31}" y2="{y+5}" stroke="#D97706" stroke-width="1.6"/>')
        for px, py in [(6,24),(11,20),(14,22),(19,15),(23,11),(28,8)]:
            s.append(f'<circle cx="{x+px}" cy="{y+py}" r="2" fill="#B45309"/>')
        # Second mini plot (within-class)
        x2 = x + 42
        s.append(f'<line x1="{x2}" y1="{y+30}" x2="{x2+34}" y2="{y+30}" stroke="#475569" stroke-width="1.2"/>')
        s.append(f'<line x1="{x2}" y1="{y+2}" x2="{x2}" y2="{y+30}" stroke="#475569" stroke-width="1.2"/>')
        s.append(f'<line x1="{x2+4}" y1="{y+22}" x2="{x2+30}" y2="{y+8}" stroke="#DC2626" stroke-width="1.5"/>')
        s.append(f'<line x1="{x2+4}" y1="{y+27}" x2="{x2+30}" y2="{y+16}" stroke="#2563EB" stroke-width="1.5"/>')

    def icon_error_split(x, y):
        xm = x + 32
        s.append(f'<line x1="{xm}" y1="{y+2}" x2="{xm}" y2="{y+30}" stroke="#475569" stroke-width="1.4" stroke-dasharray="2,2"/>')
        s.append(f'<rect x="{xm-24}" y="{y+5}" width="21" height="6" rx="1.5" fill="#2563EB"/>')
        s.append(f'<rect x="{xm-15}" y="{y+14}" width="12" height="6" rx="1.5" fill="#60A5FA"/>')
        s.append(f'<rect x="{xm+3}" y="{y+10}" width="22" height="6" rx="1.5" fill="#EA580C"/>')
        s.append(f'<rect x="{xm+3}" y="{y+20}" width="14" height="6" rx="1.5" fill="#FB923C"/>')

    def icon_pred_attr(x, y):
        # Mini decision split + diverging attribution bars
        s.append(f'<circle cx="{x+14}" cy="{y+7}" r="4.5" fill="#1E3A8A"/>')
        s.append(f'<line x1="{x+14}" y1="{y+11.5}" x2="{x+6}" y2="{y+22}" stroke="#475569" stroke-width="1.3"/>')
        s.append(f'<line x1="{x+14}" y1="{y+11.5}" x2="{x+22}" y2="{y+22}" stroke="#475569" stroke-width="1.3"/>')
        s.append(f'<circle cx="{x+6}" cy="{y+24}" r="4" fill="#DC2626"/>')
        s.append(f'<circle cx="{x+22}" cy="{y+24}" r="4" fill="#2563EB"/>')
        # Diverging bars on right
        xm = x + 52
        s.append(f'<line x1="{xm}" y1="{y+2}" x2="{xm}" y2="{y+30}" stroke="#334155" stroke-width="1.2"/>')
        s.append(f'<rect x="{xm+1.5}" y="{y+4}" width="18" height="4.8" rx="1" fill="#DC2626"/>')
        s.append(f'<rect x="{xm+1.5}" y="{y+11}" width="12" height="4.8" rx="1" fill="#EF4444"/>')
        s.append(f'<rect x="{xm-14}" y="{y+18}" width="12.5" height="4.8" rx="1" fill="#3B82F6"/>')
        s.append(f'<rect x="{xm-20}" y="{y+25}" width="18.5" height="4.8" rx="1" fill="#1D4ED8"/>')

    def icon_cptac_globe_hosp(x, y):
        # Globe on left
        gx, gy = x + 16, y + 16
        s.append(f'<circle cx="{gx}" cy="{gy}" r="13" fill="#EFF6FF" stroke="#1E3A8A" stroke-width="1.5"/>')
        s.append(f'<ellipse cx="{gx}" cy="{gy}" rx="6" ry="13" fill="none" stroke="#3B82F6" stroke-width="1.1"/>')
        s.append(f'<line x1="{gx-13}" y1="{gy}" x2="{gx+13}" y2="{gy}" stroke="#3B82F6" stroke-width="1.1"/>')
        s.append(f'<path d="M{gx-11},{gy-6} Q{gx},{gy-3} {gx+11},{gy-6}" fill="none" stroke="#3B82F6" stroke-width="0.9"/>')
        s.append(f'<path d="M{gx-11},{gy+6} Q{gx},{gy+3} {gx+11},{gy+6}" fill="none" stroke="#3B82F6" stroke-width="0.9"/>')
        # Small arrow
        s.append(f'<line x1="{x+32}" y1="{y+16}" x2="{x+43}" y2="{y+16}" stroke="#475569" stroke-width="1.6" marker-end="url(#arr-slate)"/>')
        # Hospital building + green checkmark (ZERO "AUDIT" text!)
        hx, hy = x + 48, y + 4
        s.append(f'<rect x="{hx}" y="{hy+4}" width="24" height="22" rx="2" fill="#F8FAFC" stroke="#1E3A8A" stroke-width="1.4"/>')
        s.append(f'<rect x="{hx+9}" y="{hy+8}" width="6" height="2" fill="#DC2626"/>')
        s.append(f'<rect x="{hx+11}" y="{hy+6}" width="2" height="6" fill="#DC2626"/>')
        s.append(f'<rect x="{hx+4}" y="{hy+15}" width="4" height="4" fill="#93C5FD"/>')
        s.append(f'<rect x="{hx+16}" y="{hy+15}" width="4" height="4" fill="#93C5FD"/>')
        s.append(f'<rect x="{hx+10}" y="{hy+19}" width="4" height="7" fill="#1E3A8A"/>')
        # Green check badge
        s.append(f'<circle cx="{hx+24}" cy="{hy+4}" r="6" fill="#10B981" stroke="#FFFFFF" stroke-width="1.2"/>')
        s.append(f'<polyline points="{hx+21},{hy+4} {hx+23.2},{hy+6.3} {hx+27.2},{hy+1.8}" fill="none" stroke="#FFFFFF" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>')

    # =========================================================================
    # STAGE 1A: PRIVILEGED TARGET CONSTRUCTION (Top-Left)
    # =========================================================================
    card(26, 26, 512, 184, fill="#F8FAFC", stroke="#94A3B8", sw=1.4, rx=12)
    s.append('<text x="42" y="51" class="hdr-sub">Stage 1A: Privileged Target Construction</text>')

    # 4 sub-cards inside Stage 1A
    b1a_y, b1a_h = 66, 130
    card(36, b1a_y, 108, b1a_h, fill="#FFFFFF", stroke="#CBD5E1", sw=1.2, rx=8)
    icon_matrix(72, b1a_y + 12)
    text_lines(90, b1a_y + 66, ["Bulk RNA-seq", "(~20k genes)"], cls="box-t", dy=15)
    text_lines(90, b1a_y + 102, ["log2(TPM+1)"], cls="box-s")

    card(162, b1a_y, 106, b1a_h, fill="#FFFFFF", stroke="#CBD5E1", sw=1.2, rx=8)
    icon_grn(197, b1a_y + 10)
    text_lines(215, b1a_y + 66, ["Prior GRN", "(CollecTRI /", "DoRothEA)"], cls="box-t", dy=15)

    card(284, b1a_y, 108, b1a_h, fill="#FFFFFF", stroke="#CBD5E1", sw=1.2, rx=8)
    icon_rank(312, b1a_y + 12)
    text_lines(338, b1a_y + 66, ["Intra-Patient", "Rank-ULM"], cls="box-t", dy=15)
    text_lines(338, b1a_y + 102, ["Single-Sample"], cls="box-s")

    card(408, b1a_y, 120, b1a_h, fill="#FFFFFF", stroke="#A78BFA", sw=1.4, rx=8)
    icon_matrix(450, b1a_y + 12)
    text_lines(468, b1a_y + 66, ["Candidate TFs", "(R) & Nulls"], cls="box-t", dy=15)
    text_lines(468, b1a_y + 102, ["100 TFs, 50 Seeds"], cls="box-s")

    # Arrows inside 1A
    s.append(f'<text x="153" y="{b1a_y+62}" text-anchor="middle" class="hdr-sub" fill="#475569">+</text>')
    s.append(f'<line x1="269" y1="{b1a_y+58}" x2="281" y2="{b1a_y+58}" stroke="#475569" stroke-width="1.8" marker-end="url(#arr-slate)"/>')
    s.append(f'<line x1="393" y1="{b1a_y+58}" x2="405" y2="{b1a_y+58}" stroke="#475569" stroke-width="1.8" marker-end="url(#arr-slate)"/>')

    # =========================================================================
    # STAGE 1B: VISUAL FEATURE EXTRACTION (Bottom-Left)
    # =========================================================================
    card(26, 534, 512, 180, fill="#F8FAFC", stroke="#94A3B8", sw=1.4, rx=12)
    s.append('<text x="42" y="559" class="hdr-sub">Stage 1B: Visual Feature Extraction</text>')

    b1b_y, b1b_h = 572, 128
    card(36, b1b_y, 98, b1b_h, fill="#FFFFFF", stroke="#CBD5E1", sw=1.2, rx=8)
    icon_he_patch(66, b1b_y + 12)
    text_lines(85, b1b_y + 68, ["H&E WSI", "Patches"], cls="box-t", dy=15)
    text_lines(85, b1b_y + 104, ["256×256, 20×"], cls="box-s")

    card(150, b1b_y, 124, b1b_h, fill="#EFF6FF", stroke="#3B82F6", sw=1.6, rx=8)
    icon_frozen_fm(186, b1b_y + 12)
    text_lines(212, b1b_y + 66, ["Frozen Foundation", "Model (UNI)"], cls="box-t", dy=15)
    text_lines(212, b1b_y + 104, ["Patch Bag Bᵢ"], cls="pill", color="#1D4ED8")

    card(290, b1b_y, 116, b1b_h, fill="#FFFFFF", stroke="#CBD5E1", sw=1.2, rx=8)
    icon_attn_grid(330, b1b_y + 12)
    text_lines(348, b1b_y + 66, ["RNA-Supervised", "Attention MIL"], cls="box-t", dy=15)
    s.append(f'<text x="348" y="{b1b_y+104}" text-anchor="middle" class="box-s">g<tspan baseline-shift="sub" font-size="78%">θ</tspan>(B<tspan baseline-shift="sub" font-size="78%">i</tspan>) → z<tspan baseline-shift="sub" font-size="78%">i</tspan></text>')

    card(422, b1b_y, 106, b1b_h, fill="#FFFFFF", stroke="#60A5FA", sw=1.4, rx=8)
    icon_bars(455, b1b_y + 12)
    text_lines(475, b1b_y + 66, ["Predicted", "Proxies (R̂)"], cls="box-t", dy=15)
    s.append(f'<text x="475" y="{b1b_y+104}" text-anchor="middle" class="box-s">φ<tspan baseline-shift="sub" font-size="78%">ψ</tspan>(z<tspan baseline-shift="sub" font-size="78%">i</tspan>)</text>')

    s.append(f'<line x1="135" y1="{b1b_y+58}" x2="147" y2="{b1b_y+58}" stroke="#475569" stroke-width="1.8" marker-end="url(#arr-slate)"/>')
    s.append(f'<line x1="275" y1="{b1b_y+58}" x2="287" y2="{b1b_y+58}" stroke="#475569" stroke-width="1.8" marker-end="url(#arr-slate)"/>')
    s.append(f'<line x1="407" y1="{b1b_y+58}" x2="419" y2="{b1b_y+58}" stroke="#475569" stroke-width="1.8" marker-end="url(#arr-slate)"/>')

    # =========================================================================
    # CENTER HUB: CORE SHARED BOTTLENECK
    # =========================================================================
    hx, hy, hw, hh = 384, 272, 314, 212
    card(hx, hy, hw, hh, fill="#FFFFFF", stroke="#475569", sw=1.8, rx=12, shadow=True)
    text_lines(hx + hw/2, hy + 28, ["Core Shared Bottleneck:", "Reliable TF Regulon Space (R / R̂)"], cls="hdr-sub", dy=18)

    # Inner-CV badge attached on left
    card(hx - 148, hy + 78, 156, 50, fill="#F1F5F9", stroke="#64748B", sw=1.2, rx=8)
    text_lines(hx - 70, hy + 99, ["Inner-CV Selection", "(r > 0.30, Train Only)"], cls="box-s", dy=15, color="#1E293B")

    # Colorful regulon vector bar
    bar_cols = ["#2563EB", "#3B82F6", "#0D9488", "#14B8A6", "#F97316", "#FB923C", "#7C3AED", "#A855F7", "#0EA5E9", "#EF4444"]
    bx0 = hx + 26
    for i, bc in enumerate(bar_cols):
        s.append(f'<rect x="{bx0 + i*26.2:.1f}" y="{hy + 66}" width="23.8" height="19" rx="3" fill="{bc}"/>')
    text_lines(hx + hw/2, hy + 109, ["Active TFs + 20 Modules (Complete Linkage)"], cls="box-t", dy=15)
    text_lines(hx + hw/2, hy + 128, ["MYC, STAT1, IRF1, HNF4A, CTNNB1..."], cls="box-s")

    # Legend dots inside hub
    leg_items = [(hx + 28, hy + 158, "#2563EB", "Proliferation"), (hx + 162, hy + 158, "#0D9488", "Wnt / Lineage"),
                 (hx + 28, hy + 180, "#F97316", "Interferon / Immune"), (hx + 162, hy + 180, "#7C3AED", "TGF-β / ER Stress")]
    for lx, ly, lcol, ltxt in leg_items:
        s.append(f'<circle cx="{lx}" cy="{ly-3.5}" r="4.5" fill="{lcol}"/>')
        s.append(f'<text x="{lx+10}" y="{ly}" class="small-b">{esc(ltxt)}</text>')

    # Arrows from 1A (purple dashed) & 1B (blue solid) into Center Hub
    s.append(f'<path d="M528,131 L580,131 Q594,131 594,145 L594,{hy-4}" fill="none" stroke="#7C3AED" stroke-width="3.2" stroke-dasharray="7,5" marker-end="url(#arr-purple)"/>')
    text_lines(664, 168, ["Privileged Supervision", "(Train Only)"], cls="pill", dy=15, color="#6D28D9")

    s.append(f'<path d="M528,630 L542,630 Q554,630 554,616 L554,{hy+hh+4}" fill="none" stroke="#2563EB" stroke-width="3.2" marker-end="url(#arr-blue)"/>')

    # =========================================================================
    # STAGE 2 (TOP-RIGHT, TEAL): COMPOSITION-ADJUSTED VALIDATION GATE
    # =========================================================================
    s.append('<text x="774" y="40" class="hdr-stage" style="fill:#0F766E">Stage 2: Composition-Adjusted Validation Gate</text>')
    s2y, s2h = 54, 152

    card(774, s2y, 198, s2h, fill="#F0FDFA", stroke="#0D9488", sw=1.5, rx=10)
    icon_cells_null(830, s2y + 12)
    text_lines(873, s2y + 68, ["Linear & Nonlinear Nulls"], cls="box-t")
    text_lines(873, s2y + 88, ["Ridge + GBDT: CellViT,", "BayesPrism / CIBERSORTx,", "Site, Grade & Purity"], cls="box-s", dy=15)

    card(996, s2y, 196, s2h, fill="#F0FDFA", stroke="#0D9488", sw=1.5, rx=10)
    icon_r2_chart(1056, s2y + 12)
    text_lines(1094, s2y + 68, ["OOF ΔR², Within-Class r", "& Matched Pairs"], cls="box-t", dy=15)
    text_lines(1094, s2y + 105, ["Per-Fold & 95% CIs", "BH-FDR q < 0.05"], cls="box-s", dy=15)

    card(1216, s2y, 198, s2h, fill="#F0FDFA", stroke="#0D9488", sw=1.5, rx=10)
    icon_spatial(1282, s2y + 12)
    text_lines(1315, s2y + 68, ["Resolution-Matched ST"], cls="box-t")
    text_lines(1315, s2y + 88, ["HEST-1k / Visium HD", "128 μm Tumor Patches,", "Spatial Perm. Control"], cls="box-s", dy=15)

    s.append(f'<line x1="973" y1="{s2y+74}" x2="993" y2="{s2y+74}" stroke="#0D9488" stroke-width="2.2" marker-end="url(#arr-teal)"/>')
    s.append(f'<line x1="1193" y1="{s2y+74}" x2="1213" y2="{s2y+74}" stroke="#0D9488" stroke-width="2.2" marker-end="url(#arr-teal)"/>')
    s.append('<text x="1094" y="226" text-anchor="middle" class="footnote">Biological Go/No-Go Gate: Morphological Signal Beyond Estimated Tissue Composition</text>')

    # Teal arrow from Hub -> Stage 2
    s.append(f'<path d="M{hx+hw},{hy+54} L730,{hy+54} Q742,{hy+54} 742,{hy+42} L742,{s2y+86} Q742,{s2y+74} 754,{s2y+74} L771,{s2y+74}" fill="none" stroke="#0D9488" stroke-width="3.2" marker-end="url(#arr-teal)"/>')

    # =========================================================================
    # STAGE 3 (MIDDLE-RIGHT, ORANGE): LABEL-CONDITIONED & COUNTERFACTUAL AUDIT
    # =========================================================================
    s.append('<text x="774" y="268" class="hdr-stage" style="fill:#C2410C">Stage 3: Label-Conditioned &amp; Counterfactual Post-Hoc Audit</text>')
    s3y, s3h = 282, 166

    card(774, s3y, 182, s3h, fill="#FFF7ED", stroke="#D97706", sw=1.5, rx=10)
    icon_audit_scatter(827, s3y + 14)
    s.append(f'<text x="865" y="{s3y+70}" text-anchor="middle" class="box-t">Global (ρ<tspan baseline-shift="sub" font-size="78%">audit</tspan>) &amp;</text>')
    s.append(f'<text x="865" y="{s3y+86}" text-anchor="middle" class="box-t">Conditioned Audit</text>')
    s.append(f'<text x="865" y="{s3y+106}" text-anchor="middle" class="box-s">corr(r<tspan baseline-shift="sub" font-size="78%">k</tspan>, s | y, site, c)</text>')
    text_lines(865, s3y + 123, ["Separate MSI-H & MSS,", "95% Bootstrap CIs"], cls="box-s", dy=15)

    card(980, s3y, 224, s3h, fill="#FFF7ED", stroke="#D97706", sw=1.5, rx=10)
    text_lines(1092, s3y + 24, ["Calibration & Counterfactuals"], cls="box-t")
    s.append(f'<line x1="992" y1="{s3y+34}" x2="1192" y2="{s3y+34}" stroke="#FDBA74" stroke-width="1"/>')
    bullets = [
        ("#64748B", "Negative (~0):", "Permuted & Site-Only (TSS)"),
        ("#DC2626", "Counterfactual:", "Inject / Remove / Reverse"),
        ("#0D9488", "Controls:", "Matched-AUROC & Oracle"),
    ]
    for idx_b, (bcol, bhead, bsub) in enumerate(bullets):
        by_b = s3y + 56 + idx_b * 36
        s.append(f'<circle cx="998" cy="{by_b-3.5}" r="4" fill="{bcol}"/>')
        s.append(f'<text x="1008" y="{by_b}" class="box-t" style="font-size:11.4px">{esc(bhead)}</text>')
        s.append(f'<text x="1008" y="{by_b+15}" class="box-s" style="font-size:10.5px">{esc(bsub)}</text>')

    card(1228, s3y, 186, s3h, fill="#FFF7ED", stroke="#D97706", sw=1.5, rx=10)
    icon_error_split(1289, s3y + 14)
    text_lines(1321, s3y + 70, ["Error Dissection"], cls="box-t")
    text_lines(1321, s3y + 92, ["Visual Errors (m > 0)", "vs.", "Molecular Discordance", "(m ≤ 0)"], cls="box-s", dy=15)

    s.append(f'<line x1="957" y1="{s3y+80}" x2="977" y2="{s3y+80}" stroke="#D97706" stroke-width="2.2" marker-end="url(#arr-orange)"/>')
    s.append(f'<line x1="1205" y1="{s3y+80}" x2="1225" y2="{s3y+80}" stroke="#D97706" stroke-width="2.2" marker-end="url(#arr-orange)"/>')

    # Orange arrow from Hub -> Stage 3
    s.append(f'<line x1="{hx+hw}" y1="{s3y+80}" x2="771" y2="{s3y+80}" stroke="#D97706" stroke-width="3.2" marker-end="url(#arr-orange)"/>')

    # Independent Frozen Black-Box Classifiers card positioned cleanly below Center Hub
    bbx, bby, bbw, bbh = 576, 566, 146, 118
    card(bbx, bby, bbw, bbh, fill="#F8FAFC", stroke="#64748B", sw=1.4, rx=9, shadow=True)
    icon_he_patch(bbx + 54, bby + 12, 38, 32)
    text_lines(bbx + bbw/2, bby + 65, ["Independent Frozen", "Black-Box Classifiers"], cls="box-t", dy=15)
    text_lines(bbx + bbw/2, bby + 99, ["(ABMIL / CLAM)"], cls="box-s")

    # =========================================================================
    # STAGE 4 (BOTTOM-RIGHT, NAVY BLUE): REGULON-GOVERNED CLASSIFIER & ZERO-SHOT
    # =========================================================================
    s.append('<text x="774" y="494" class="hdr-stage" style="fill:#1E3A8A">Stage 4: Regulon-Governed Classifier &amp; Zero-Shot Test</text>')
    s4y = 508

    # Primary Core Model (Upper Navy Box)
    card(774, s4y, 248, 110, fill="#EFF6FF", stroke="#1E3A8A", sw=2.2, rx=10, shadow=True)
    text_lines(898, s4y + 24, ["Primary: Cross-Fitted Linear", "TF-Only CBM (Ŷ = W·R̂)"], cls="box-t", dy=16, color="#1E3A8A")
    s.append(f'<rect x="786" y="{s4y+52}" width="224" height="48" rx="6" fill="#FFFFFF" stroke="#93C5FD" stroke-width="1"/>')
    s.append(f'<circle cx="801" cy="{s4y+76}" r="7.5" fill="#1E3A8A"/>')
    s.append(f'<polyline points="797,{s4y+76} 800,{s4y+79} 805.5,{s4y+72.5}" fill="none" stroke="#FFFFFF" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>')
    text_lines(816, s4y + 71, ["Measured-RNA Substitution", "Non-Inferiority & Boot. >90%"], cls="box-s", dy=15, anchor="start", color="#1E293B")

    # Secondary Extension (Lower Slate Box)
    s4ry = s4y + 126
    card(774, s4ry, 248, 86, fill="#F8FAFC", stroke="#64748B", sw=1.4, rx=10)
    s.append(f'<line x1="790" y1="{s4ry+20}" x2="790" y2="{s4ry+52}" stroke="#475569" stroke-width="1.8"/>')
    s.append(f'<line x1="783" y1="{s4ry+52}" x2="816" y2="{s4ry+52}" stroke="#475569" stroke-width="1.8"/>')
    s.append(f'<rect x="790" y="{s4ry+44}" width="8" height="8" fill="none" stroke="#475569" stroke-width="1.2"/>')
    s.append(f'<text x="799" y="{s4ry+34}" class="pill" style="fill:#475569;font-size:10.5px">L<tspan baseline-shift="sub" font-size="78%">orth</tspan></text>')
    text_lines(926, s4ry + 25, ["Secondary Extension:"], cls="box-t", color="#334155")
    s.append(f'<text x="926" y="{s4ry+42}" text-anchor="middle" class="box-t" style="fill:#334155">Constrained Residual g<tspan baseline-shift="sub" font-size="78%">res</tspan>(B<tspan baseline-shift="sub" font-size="78%">i</tspan>)</text>')
    text_lines(922, s4ry + 68, ["Low-Capacity MIL + Shapley Share"], cls="box-s")

    # Merged Clinical Prediction + TF Attributions
    card(1056, s4y + 34, 168, 144, fill="#F8FAFC", stroke="#1E3A8A", sw=1.5, rx=10)
    icon_pred_attr(1104, s4y + 48)
    text_lines(1140, s4y + 104, ["Clinical Prediction (Ŷ)", "+ TF / Module", "Attributions"], cls="box-t", dy=16)
    text_lines(1140, s4y + 160, ["MSI-H / Stage + Partial Flag"], cls="box-s")

    # Zero-Shot External Test (CPTAC-2)
    card(1250, s4y + 34, 164, 144, fill="#EFF6FF", stroke="#1E3A8A", sw=1.5, rx=10)
    icon_cptac_globe_hosp(1295, s4y + 48)
    text_lines(1332, s4y + 104, ["Zero-Shot Visual Test", "(CPTAC-2)"], cls="box-t", dy=16, color="#1E3A8A")
    text_lines(1332, s4y + 144, ["H&E-Only, Frozen", "FFPE / Frozen Stratified"], cls="box-s", dy=15)

    # Connectors inside Stage 4
    s.append(f'<path d="M1022,{s4y+55} L1036,{s4y+55} Q1042,{s4y+55} 1042,{s4y+62} L1042,{s4y+90} Q1042,{s4y+96} 1048,{s4y+96} L1053,{s4y+96}" fill="none" stroke="#1E3A8A" stroke-width="2.2" marker-end="url(#arr-navy)"/>')
    s.append(f'<path d="M1022,{s4ry+43} L1036,{s4ry+43} Q1042,{s4ry+43} 1042,{s4ry+36} L1042,{s4y+122} Q1042,{s4y+116} 1048,{s4y+116} L1053,{s4y+116}" fill="none" stroke="#64748B" stroke-width="2.0" marker-end="url(#arr-gray)"/>')
    s.append(f'<line x1="1225" y1="{s4y+106}" x2="1247" y2="{s4y+106}" stroke="#1E3A8A" stroke-width="2.2" marker-end="url(#arr-navy)"/>')

    # =========================================================================
    # CROSS-STAGE ROUTING FROM B_i (Independent Black-Box & Independent Residual)
    # =========================================================================
    # 1) Hub -> Stage 4 Primary Core Model (thick navy arrow)
    s.append(f'<path d="M{hx+hw},{hy+168} L726,{hy+168} Q738,{hy+168} 738,{hy+180} L738,{s4y+43} Q738,{s4y+55} 750,{s4y+55} L771,{s4y+55}" fill="none" stroke="#1E3A8A" stroke-width="3.2" marker-end="url(#arr-navy)"/>')

    # 2) Frozen Foundation Model (B_i) -> Independent Frozen Black-Box Classifiers -> Stage 3
    s.append('<path d="M222,700 L222,724 Q222,732 230,732 L552,732 Q560,732 560,724 L560,633 Q560,625 568,625 L573,625" fill="none" stroke="#475569" stroke-width="2.0" marker-end="url(#arr-slate)"/>')
    s.append('<path d="M649,566 L649,514 Q649,506 657,506 L728,506" fill="none" stroke="#475569" stroke-width="2.0"/>')
    s.append('<path d="M748,506 L756,506 Q764,506 764,498 L764,418 Q764,410 771,410" fill="none" stroke="#475569" stroke-width="2.0" marker-end="url(#arr-slate)"/>')
    s.append('<path d="M728,506 Q738,496 748,506" fill="none" stroke="#475569" stroke-width="2.0"/>')

    # 3) Frozen Foundation Model (B_i) -> Independent Residual Path
    s.append(f'<path d="M202,700 L202,756 Q202,764 210,764 L750,764 Q758,764 758,756 L758,{s4ry+43} Q758,{s4ry+43} 771,{s4ry+43}" fill="none" stroke="#64748B" stroke-width="2.0" stroke-dasharray="6,4" marker-end="url(#arr-gray)"/>')
    s.append('<text x="480" y="784" text-anchor="middle" class="pill" style="fill:#334155">Independent Residual Path Directly from Patch Bag B<tspan baseline-shift="sub" font-size="78%">i</tspan> (Bypasses Stage 1B MIL)</text>')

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
@page {{ size: 1440px 810px; margin: 0; }}
html, body {{ margin: 0; padding: 0; width: 1440px; height: 810px; overflow: hidden; background: #fff; }}
svg {{ display: block; width: 1440px; height: 810px; }}
</style></head><body>{svg_text}</body></html>"""
    html_path.write_text(html_text, encoding="utf-8")
    file_url = html_path.resolve().as_uri()

    subprocess.run(
        [
            str(chrome),
            "--headless=new",
            "--disable-gpu",
            "--force-device-scale-factor=2",
            "--window-size=1440,810",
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
    svg_path = out_dir / "fig1_method_architecture.svg"
    png_path = out_dir / "fig1_method_architecture.png"
    pdf_path = out_dir / "fig1_method_architecture.pdf"

    svg_path.write_text(build_svg(), encoding="utf-8")
    export_via_chrome(svg_path, png_path, pdf_path)
    print(f"Generated Figure 1 (SVG): {svg_path} ({svg_path.stat().st_size/1024:.1f} KB)")
    print(f"Generated Figure 1 (PNG): {png_path} ({png_path.stat().st_size/1024:.1f} KB)")
    print(f"Generated Figure 1 (PDF): {pdf_path} ({pdf_path.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
