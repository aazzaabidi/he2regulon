r"""Generate a clean, A4-readable simplified Method Overview figure (Figure 1 for main text).

Design target for Elsevier MLWA (16 cm textwidth on A4):
  - Compact logical canvas: 980 x 540 px  (~61 px/cm -> 12 px = 8.4 pt, 14 px = 9.8 pt printed!)
  - NO top figure title banner (title goes in Overleaf \caption{})
  - Zero tiny footnotes or dense text; crisp vector SVG -> 300-DPI PNG & Vector PDF.
  - Keep detailed diagram (fig1_method_architecture.pdf) for Supplementary Material.
"""

from __future__ import annotations

import subprocess
from pathlib import Path


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_svg() -> tuple[str, int, int]:
    W, H = 980, 540
    s: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<defs>",
        '  <marker id="arr-slate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M1,1 L9,5 L1,9 z" fill="#475569"/></marker>',
        '  <marker id="arr-purple" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M1,1 L9,5 L1,9 z" fill="#7C3AED"/></marker>',
        '  <marker id="arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M1,1 L9,5 L1,9 z" fill="#0D9488"/></marker>',
        '  <marker id="arr-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M1,1 L9,5 L1,9 z" fill="#D97706"/></marker>',
        '  <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M1,1 L9,5 L1,9 z" fill="#1D4ED8"/></marker>',
        "</defs>",
        "<style>",
        "  text { font-family: 'Segoe UI', Arial, Helvetica, sans-serif; fill: #0F172A; }",
        "  .stage { font-size: 13.5px; font-weight: 800; }",
        "  .btitle { font-size: 12.2px; font-weight: 700; }",
        "  .bsub { font-size: 11px; fill: #334155; }",
        "  .tag { font-size: 10.5px; font-weight: 700; }",
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
    ]

    def fmt_math(txt: str) -> str:
        """Escape text and render clean SVG subscripts for math tokens."""
        t = esc(txt)
        repls = [
            ("g_θ", 'g<tspan baseline-shift="sub" font-size="78%">θ</tspan>'),
            ("B_i", 'B<tspan baseline-shift="sub" font-size="78%">i</tspan>'),
            ("ρ_audit", 'ρ<tspan baseline-shift="sub" font-size="78%">audit</tspan>'),
            ("ρ_cond", 'ρ<tspan baseline-shift="sub" font-size="78%">cond</tspan>'),
            ("g_res", 'g<tspan baseline-shift="sub" font-size="78%">res</tspan>'),
        ]
        for a, b in repls:
            t = t.replace(a, b)
        return t

    def box(x, y, w, h, title, lines, fill="#FFFFFF", stroke="#94A3B8", sw=1.4, title_col="#0F172A", y_shift=0):
        s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
        total_h = 16 + len(lines) * 15
        y0 = y + (h - total_h) / 2 + 13 + y_shift
        s.append(f'<text x="{x+w/2:.1f}" y="{y0:.1f}" text-anchor="middle" class="btitle" style="fill:{title_col}">{fmt_math(title)}</text>')
        for i, ln in enumerate(lines):
            s.append(f'<text x="{x+w/2:.1f}" y="{y0 + 16 + i*15:.1f}" text-anchor="middle" class="bsub">{fmt_math(ln)}</text>')

    # ================= LEFT COLUMN: STAGE 1 (Privileged Representation) =================
    # Stage 1 outer panel
    s.append('<rect x="14" y="14" width="386" height="512" rx="12" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.5"/>')
    s.append('<rect x="14" y="14" width="386" height="32" rx="12" fill="#E2E8F0"/>')
    s.append('<text x="28" y="35" class="stage">Stage 1: Privileged Representation Learning</text>')

    # Stage 1A: Bulk RNA -> Rank-ULM (Train Only)
    s.append('<rect x="28" y="58" width="358" height="104" rx="10" fill="#F5F3FF" stroke="#C4B5FD" stroke-width="1.3" stroke-dasharray="5,3"/>')
    s.append('<text x="40" y="76" class="tag" style="fill:#6D28D9">Stage 1A — Privileged Targets (Train / Audit Only)</text>')
    box(40, 86, 152, 64, "Bulk RNA-seq", ["~20k genes + CollecTRI", "Intra-patient rank-ULM"], fill="#FFFFFF", stroke="#A78BFA")
    box(222, 86, 152, 64, "100 TF Proxies (R)", ["Frozen monomer pool", "+ 50-seed random nulls"], fill="#FFFFFF", stroke="#8B5CF6", title_col="#5B21B6")
    s.append('<line x1="192" y1="118" x2="218" y2="118" stroke="#7C3AED" stroke-width="2" marker-end="url(#arr-purple)"/>')

    # Core Shared Bottleneck (Center-Left)
    box(58, 198, 298, 92, "Core Shared Regulon Bottleneck (R / R̂)",
        ["Inner-CV reliability gate (r > 0.30, train-only)", "Active TF Regulons + 20 Collinearity Modules"],
        fill="#EFF6FF", stroke="#2563EB", sw=2.0, title_col="#1E3A8A", y_shift=-7)
    # Small colorful module strip inside bottleneck box
    m_cols = ["#2563EB", "#0D9488", "#D97706", "#DC2626", "#7C3AED", "#0284C7", "#16A34A", "#EA580C"]
    for idx, mc in enumerate(m_cols):
        s.append(f'<rect x="{127 + idx*20}" y="274" width="16" height="8" rx="2" fill="{mc}"/>')

    # Dashed purple arrow: Stage 1A -> Bottleneck
    s.append('<line x1="298" y1="150" x2="298" y2="194" stroke="#7C3AED" stroke-width="2.2" stroke-dasharray="5,3" marker-end="url(#arr-purple)"/>')
    s.append('<text x="306" y="177" class="tag" style="fill:#6D28D9">Supervision</text>')

    # Stage 1B: H&E WSI -> UNI + Attention MIL -> R_hat
    s.append('<rect x="28" y="324" width="358" height="120" rx="10" fill="#EFF6FF" stroke="#93C5FD" stroke-width="1.3"/>')
    s.append('<text x="40" y="342" class="tag" style="fill:#1D4ED8">Stage 1B — Visual Encoder (H&amp;E-Only Inference)</text>')
    box(40, 354, 152, 76, "H&E WSI Patches", ["256×256 @ 20×", "Frozen UNI (d = 1024)"], fill="#FFFFFF", stroke="#60A5FA")
    box(222, 354, 152, 76, "Attention MIL (g_θ)", ["Predicts TF proxies R̂", "from slide bag B_i"], fill="#FFFFFF", stroke="#3B82F6", title_col="#1D4ED8")
    s.append('<line x1="192" y1="392" x2="218" y2="392" stroke="#1D4ED8" stroke-width="2" marker-end="url(#arr-blue)"/>')

    # Blue arrow: Stage 1B -> Bottleneck
    s.append('<line x1="298" y1="354" x2="298" y2="294" stroke="#1D4ED8" stroke-width="2.2" marker-end="url(#arr-blue)"/>')

    # Independent Frozen Black-Box Classifiers strip at bottom-left
    box(40, 458, 334, 54, "Independent Black-Box Classifiers",
        ["Frozen ABMIL / CLAM directly on patch bags B_i"],
        fill="#FFF7ED", stroke="#F59E0B", title_col="#9A3412")
    s.append('<path d="M 116 430 L 116 454" fill="none" stroke="#475569" stroke-width="1.8" marker-end="url(#arr-slate)"/>')

    # ================= RIGHT COLUMN: STAGES 2, 3, AND 4 =================
    rx, rw = 442, 524

    # --- STAGE 2 (Top-Right): Composition & Spatial Gate ---
    s.append(f'<rect x="{rx}" y="14" width="{rw}" height="150" rx="12" fill="#F0FDFA" stroke="#0D9488" stroke-width="1.6"/>')
    s.append(f'<text x="{rx+16}" y="36" class="stage" style="fill:#0F766E">Stage 2: Composition-Adjusted Validation Gate</text>')
    box(rx + 16, 48, 154, 80, "Confounder Nulls", ["Linear (Ridge) &", "Nonlinear (GBDT)", "H&E + RNA + Site"], fill="#FFFFFF", stroke="#5EEAD4")
    box(rx + 186, 48, 154, 80, "Incremental Signal", ["Out-of-fold ΔR²", "Within-class r", "Matched pairs"], fill="#FFFFFF", stroke="#14B8A6")
    box(rx + 356, 48, 152, 80, "Spatial Validation", ["HEST-1k / Visium HD", "128 μm bins, tumor", "Spatial perm. test"], fill="#FFFFFF", stroke="#0D9488")
    s.append(f'<line x1="{rx+170}" y1="88" x2="{rx+182}" y2="88" stroke="#0D9488" stroke-width="2" marker-end="url(#arr-teal)"/>')
    s.append(f'<line x1="{rx+340}" y1="88" x2="{rx+352}" y2="88" stroke="#0D9488" stroke-width="2" marker-end="url(#arr-teal)"/>')
    s.append(f'<text x="{rx+rw/2:.1f}" y="150" text-anchor="middle" class="tag" style="fill:#0F766E">Tests morphological signal beyond estimated tissue composition</text>')

    # --- STAGE 3 (Middle-Right): Calibrated Post-Hoc Audit ---
    s.append(f'<rect x="{rx}" y="182" width="{rw}" height="156" rx="12" fill="#FFFBEB" stroke="#D97706" stroke-width="1.6"/>')
    s.append(f'<text x="{rx+16}" y="204" class="stage" style="fill:#B45309">Stage 3: Calibrated Post-Hoc Shortcut Audit</text>')
    box(rx + 16, 216, 154, 86, "Regulon Alignment", ["Global ρ_audit &", "Label-conditioned", "ρ_cond (MSI-H/MSS)"], fill="#FFFFFF", stroke="#FCD34D")
    box(rx + 186, 216, 154, 86, "Calibration Controls", ["Permuted & TSS nulls", "Counterfactual bias", "Matched-AUROC"], fill="#FFFFFF", stroke="#F59E0B")
    box(rx + 356, 216, 152, 86, "Error Dissection", ["Visual errors (m > 0)", "vs. Molecular", "discordance (m ≤ 0)"], fill="#FFFFFF", stroke="#D97706")
    s.append(f'<line x1="{rx+170}" y1="259" x2="{rx+182}" y2="259" stroke="#D97706" stroke-width="2" marker-end="url(#arr-amber)"/>')
    s.append(f'<line x1="{rx+340}" y1="259" x2="{rx+352}" y2="259" stroke="#D97706" stroke-width="2" marker-end="url(#arr-amber)"/>')
    s.append(f'<text x="{rx+rw/2:.1f}" y="324" text-anchor="middle" class="tag" style="fill:#B45309">Separates genuine biological learners from matched-AUROC shortcuts</text>')

    # --- STAGE 4 (Bottom-Right): Ante-Hoc Linear CBM & Zero-Shot Test ---
    s.append(f'<rect x="{rx}" y="356" width="{rw}" height="170" rx="12" fill="#EFF6FF" stroke="#1D4ED8" stroke-width="1.6"/>')
    s.append(f'<text x="{rx+16}" y="378" class="stage" style="fill:#1E40AF">Stage 4: Ante-Hoc Linear CBM &amp; Zero-Shot Test</text>')
    box(rx + 16, 390, 178, 72, "Primary: Linear TF-Only", ["Cross-fitted Ŷ = W·R̂", "Non-inferiority vs. MIL"], fill="#FFFFFF", stroke="#1D4ED8", sw=2.0, title_col="#1E3A8A")
    box(rx + 16, 470, 178, 44, "Optional Residual g_res(B_i)", ["Constrained + Shapley share"], fill="#F8FAFC", stroke="#94A3B8", sw=1.2)
    box(rx + 212, 396, 140, 110, "Faithfulness", ["TF / Mod. attributions", "Measured-RNA sub.", "Oracle gap", "Bootstrap >90%"], fill="#FFFFFF", stroke="#3B82F6")
    box(rx + 368, 396, 140, 110, "Zero-Shot Test", ["CPTAC-2 (N = 106)", "H&E-Only, frozen", "FFPE / Frozen", "stratified"], fill="#FFFFFF", stroke="#1D4ED8")
    s.append(f'<line x1="{rx+194}" y1="426" x2="{rx+208}" y2="426" stroke="#1D4ED8" stroke-width="2" marker-end="url(#arr-blue)"/>')
    s.append(f'<line x1="{rx+194}" y1="492" x2="{rx+208}" y2="478" stroke="#64748B" stroke-width="1.5" stroke-dasharray="4,2" marker-end="url(#arr-slate)"/>')
    s.append(f'<line x1="{rx+352}" y1="451" x2="{rx+364}" y2="451" stroke="#1D4ED8" stroke-width="2" marker-end="url(#arr-blue)"/>')

    # ================= CONNECTORS: BOTTLENECK -> STAGES 2, 3, 4 =================
    # Bottleneck right edge = (356, 244)
    # To Stage 2 (y=88)
    s.append(f'<path d="M 356 226 L 418 226 L 418 88 L {rx-4} 88" fill="none" stroke="#0D9488" stroke-width="2.4" marker-end="url(#arr-teal)"/>')
    # To Stage 3 (y=244)
    s.append(f'<path d="M 356 244 L {rx-4} 244" fill="none" stroke="#D97706" stroke-width="2.4" marker-end="url(#arr-amber)"/>')
    # To Stage 4 (y=426)
    s.append(f'<path d="M 356 262 L 418 262 L 418 426 L {rx-4} 426" fill="none" stroke="#1D4ED8" stroke-width="2.4" marker-end="url(#arr-blue)"/>')
    # Black-box classifier -> Stage 3 (dashed amber/slate routing neatly along x=428)
    s.append(f'<path d="M 374 485 L 430 485 L 430 278 L {rx-4} 278" fill="none" stroke="#475569" stroke-width="1.8" marker-end="url(#arr-slate)"/>')

    s.append("</svg>")
    return "\n".join(s), W, H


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
    url = html_path.resolve().as_uri()
    subprocess.run(
        [str(chrome), "--headless=new", "--disable-gpu", "--force-device-scale-factor=2.5",
         f"--window-size={w},{h}", "--hide-scrollbars", f"--screenshot={png_path.resolve()}", url],
        check=True, capture_output=True,
    )
    subprocess.run(
        [str(chrome), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
         f"--print-to-pdf={pdf_path.resolve()}", url],
        check=True, capture_output=True,
    )
    html_path.unlink(missing_ok=True)


def main() -> None:
    out_dir = Path("results/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    svg, w, h = build_svg()
    svg_p = out_dir / "fig1_method_simplified.svg"
    png_p = out_dir / "fig1_method_simplified.png"
    pdf_p = out_dir / "fig1_method_simplified.pdf"
    svg_p.write_text(svg, encoding="utf-8")
    export_svg(svg_p, png_p, pdf_p, w, h)
    print(f"Generated fig1_method_simplified: PNG ({png_p.stat().st_size/1024:.1f} KB) | PDF ({pdf_p.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
