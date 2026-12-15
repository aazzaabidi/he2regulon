"""Step 1a (MLWA Fair Baselines & Confounders):
  1. Download & cache DoRothEA A-C (OmniPath) and MSigDB Hallmarks 50 (Enrichr).
  2. Query GDC for anatomical resection site (Right Colon / Left Colon / Rectum) on TCGA-CRC & CPTAC-2.
  3. Verify / build a site-disjoint, MSI-balanced 5-fold CV split (zero TSS overlap).
"""

from __future__ import annotations

import csv
import json
import random
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DOROTHEA_URL = "https://omnipathdb.org/interactions?datasets=dorothea&dorothea_levels=A,B,C&organisms=9606&genesymbols=1"
HALLMARKS_URL = "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=MSigDB_Hallmark_2020"
GDC_CASES_URL = "https://api.gdc.cancer.gov/cases"


def download_cached(url: str, dest: Path, label: str) -> Path:
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"[Prior] Cached {label}: {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Prior] Downloading {label} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "he2regulon/0.2"})
    with urllib.request.urlopen(req, timeout=90) as resp:
        raw = resp.read()
    dest.write_bytes(raw)
    print(f"[Prior] Saved {len(raw)/1024:.1f} KB -> {dest}")
    return dest


def map_anatomical_region(site_str: str, project_id: str = "") -> str:
    """Standard colorectal oncology anatomical grouping: Right Colon, Left Colon, Rectum, Unspecified."""
    s = (site_str or "").strip().lower()
    if any(k in s for k in ["cecum", "ascending", "hepatic flexure", "transverse", "appendix"]):
        return "Right Colon"
    if any(k in s for k in ["splenic flexure", "descending", "sigmoid"]):
        return "Left Colon"
    if any(k in s for k in ["rectosigmoid", "rectum"]):
        return "Rectum"
    if project_id == "TCGA-READ":
        return "Rectum"
    return "Unspecified"


def fetch_gdc_anatomical(projects: list[str], primary_sites: list[str] | None = None) -> dict[str, dict[str, str]]:
    content: list[dict[str, Any]] = [
        {"op": "in", "content": {"field": "project.project_id", "value": projects}}
    ]
    if primary_sites:
        content.append({"op": "in", "content": {"field": "primary_site", "value": primary_sites}})
    payload = {
        "filters": {"op": "and", "content": content},
        "fields": "submitter_id,project.project_id,primary_site,diagnoses.tissue_or_organ_of_origin,diagnoses.site_of_resection_or_biopsy,diagnoses.tumor_grade",
        "format": "JSON",
        "size": "2000",
    }
    req = urllib.request.Request(
        GDC_CASES_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "he2regulon/0.2"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        hits = json.loads(resp.read().decode("utf-8"))["data"]["hits"]

    out: dict[str, dict[str, str]] = {}
    for h in hits:
        pid = h.get("submitter_id", "")
        if not pid:
            continue
        proj = (h.get("project") or {}).get("project_id", "")
        diag = (h.get("diagnoses") or [{}])[0] or {}
        origin = diag.get("tissue_or_organ_of_origin") or diag.get("site_of_resection_or_biopsy") or h.get("primary_site") or ""
        grade = diag.get("tumor_grade") or ""
        out[pid] = {
            "anatomical_raw": origin,
            "anatomical_region": map_anatomical_region(origin, proj),
            "tumor_grade": grade,
        }
    return out


def build_msi_balanced_tss_splits(
    cohort_csv: Path,
    msi_csv: Path,
    out_csv: Path,
    n_folds: int = 5,
    seed: int = 42,
) -> None:
    """Site-disjoint, class-balanced grouped 5-fold CV optimizing MSI-H balance across unseen TSS sites."""
    with cohort_csv.open("r", encoding="utf-8") as f:
        cohort = list(csv.DictReader(f))
    msi_map: dict[str, int | str] = {}
    with msi_csv.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            msi_map[r["patient_id"]] = int(r["msi_high"]) if r["msi_high"] in ("0", "1") else ""

    by_tss: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in cohort:
        r["msi_high"] = msi_map.get(r["patient_id"], "")
        by_tss[r["tss_code"]].append(r)

    labeled = [r for r in cohort if r["msi_high"] in (0, 1)]
    global_msi_rate = sum(1 for r in labeled if r["msi_high"] == 1) / max(1, len(labeled))

    # Multi-start search over 200 shuffles to find best site-disjoint MSI-balanced + size-balanced split
    best_assign: dict[str, int] | None = None
    best_obj = float("inf")
    rng = random.Random(seed)

    tss_items_base = list(by_tss.items())
    for trial in range(200):
        items = list(tss_items_base)
        rng.shuffle(items)
        items.sort(key=lambda kv: len(kv[1]), reverse=True)

        f_tot = [0] * n_folds
        f_lab = [0] * n_folds
        f_pos = [0] * n_folds
        t2f: dict[str, int] = {}

        for tss, grp in items:
            gt = len(grp)
            gl = sum(1 for r in grp if r["msi_high"] in (0, 1))
            gp = sum(1 for r in grp if r["msi_high"] == 1)
            bf, bs = 0, float("inf")
            for f in range(n_folds):
                nt, nl, np_ = f_tot[f] + gt, f_lab[f] + gl, f_pos[f] + gp
                rate = (np_ / nl) if nl > 0 else global_msi_rate
                sc = (nt / (len(cohort) / n_folds)) + abs(rate - global_msi_rate) * 6.0
                if sc < bs:
                    bs, bf = sc, f
            t2f[tss] = bf
            f_tot[bf] += gt
            f_lab[bf] += gl
            f_pos[bf] += gp

        rates = [(f_pos[f] / max(1, f_lab[f])) for f in range(n_folds)]
        obj = (max(rates) - min(rates)) * 5.0 + (max(f_tot) - min(f_tot)) / len(cohort)
        if obj < best_obj:
            best_obj = obj
            best_assign = dict(t2f)

    assert best_assign is not None
    # Strict zero TSS leakage check
    for f in range(n_folds):
        va_t = {t for t, ff in best_assign.items() if ff == f}
        tr_t = {t for t, ff in best_assign.items() if ff != f}
        assert not (va_t & tr_t)

    # Parse stage_advanced too
    def parse_stage(s: str) -> int | str:
        u = (s or "").strip().upper()
        if not u or "UNKNOWN" in u or "NOT REPORTED" in u or u == "STAGE X":
            return ""
        if u.startswith("STAGE III") or u.startswith("STAGE IV"):
            return 1
        if u.startswith("STAGE I") or u.startswith("STAGE II"):
            return 0
        return ""

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        cols = ["patient_id", "project_id", "tss_code", "msi_high", "stage", "stage_advanced", "fold"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in cohort:
            w.writerow(
                {
                    "patient_id": r["patient_id"],
                    "project_id": r["project_id"],
                    "tss_code": r["tss_code"],
                    "msi_high": r["msi_high"],
                    "stage": r["stage"],
                    "stage_advanced": parse_stage(r["stage"]),
                    "fold": best_assign[r["tss_code"]],
                }
            )

    print("\n=== Site-Disjoint, MSI-Balanced 5-Fold CV Summary (Zero Hospital Leakage) ===")
    for f in range(n_folds):
        fr = [r for r in cohort if best_assign[r["tss_code"]] == f]
        ts = {r["tss_code"] for r in fr}
        ml = [r for r in fr if r["msi_high"] in (0, 1)]
        mp = sum(1 for r in ml if r["msi_high"] == 1)
        sl = [r for r in fr if parse_stage(r["stage"]) in (0, 1)]
        sp = sum(1 for r in sl if parse_stage(r["stage"]) == 1)
        print(
            f"  Fold {f}: {len(fr):3d} pts | {len(ts):2d} TSS | "
            f"MSI-H={mp:2d}/{len(ml):3d} ({100*mp/max(1,len(ml)):4.1f}%) | "
            f"Stage III/IV={sp:2d}/{len(sl):3d} ({100*sp/max(1,len(sl)):4.1f}%)"
        )
    print(f"Saved balanced CV splits -> {out_csv}")


def main() -> None:
    download_cached(DOROTHEA_URL, Path("data/prior/dorothea_abc_human.tsv"), "DoRothEA A-C")
    download_cached(HALLMARKS_URL, Path("data/prior/msigdb_hallmarks_50.gmt"), "MSigDB Hallmarks (50)")

    # Fetch anatomical site & grade confounders
    tcga_anat = fetch_gdc_anatomical(["TCGA-COAD", "TCGA-READ"])
    cptac_anat = fetch_gdc_anatomical(["CPTAC-2", "CPTAC-3"], ["Colon", "Rectosigmoid junction", "Rectum"])

    for tag, man_file, anat_map in [
        ("tcga_crc", Path("data/manifests/tcga_crc_paired_cohort.csv"), tcga_anat),
        ("cptac_crc", Path("data/manifests/cptac_crc_cohort.csv"), cptac_anat),
    ]:
        with man_file.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        out_p = Path(f"data/manifests/{tag}_confounders.csv")
        out_rows = []
        for r in rows:
            pid = r["patient_id"]
            a = anat_map.get(pid, {"anatomical_raw": "", "anatomical_region": "Unspecified", "tumor_grade": ""})
            out_rows.append({"patient_id": pid, **a})
        with out_p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
            w.writeheader()
            w.writerows(out_rows)
        print(f"[{tag}] Anatomical regions: {dict(Counter(x['anatomical_region'] for x in out_rows))} -> {out_p}")

    build_msi_balanced_tss_splits(
        Path("data/manifests/tcga_crc_paired_cohort.csv"),
        Path("data/manifests/tcga_crc_msi_labels.csv"),
        Path("data/splits/tcga_crc_tss_msi_balanced_5fold.csv"),
    )


if __name__ == "__main__":
    main()
