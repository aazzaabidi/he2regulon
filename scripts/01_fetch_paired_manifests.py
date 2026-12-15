"""Stage 0: Query live NCI GDC REST API to build paired H&E WSI + bulk RNA-seq manifests.

Zero external binary dependencies (uses Python stdlib only) so it runs cleanly on
Windows/Linux, 32-bit or 64-bit Python. Outputs:
  - data/manifests/<tag>_paired_cohort.csv   (patient-level paired WSI + RNA + clinical + TSS)
  - data/manifests/<tag>_gdc_wsi_manifest.txt (gdc-client compatible)
  - data/manifests/<tag>_gdc_rna_manifest.txt (gdc-client compatible)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

GDC_FILES_URL = "https://api.gdc.cancer.gov/files"


def gdc_post_files(filters: dict[str, Any], fields: list[str], size: int = 5000) -> list[dict[str, Any]]:
    """Query GDC /files endpoint via POST with pagination."""
    hits: list[dict[str, Any]] = []
    offset = 0
    while True:
        payload = {
            "filters": filters,
            "fields": ",".join(fields),
            "format": "JSON",
            "size": str(size),
            "from": str(offset),
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            GDC_FILES_URL,
            data=data,
            headers={"Content-Type": "application/json", "User-Agent": "he2regulon/0.1"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_text = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"GDC API HTTP {exc.code}: {err_text[:400]}") from exc

        page_hits = body["data"]["hits"]
        hits.extend(page_hits)
        pagination = body["data"]["pagination"]
        total = pagination["total"]
        if len(hits) >= total or not page_hits:
            break
        offset += len(page_hits)
    return hits


def _safe_first(items: Any, default: Any = None) -> Any:
    if isinstance(items, list) and items:
        return items[0]
    return default


def extract_case_metadata(hit: dict[str, Any]) -> dict[str, Any] | None:
    case = _safe_first(hit.get("cases"))
    if not case:
        return None

    submitter_id = case.get("submitter_id", "")
    project_id = (case.get("project") or {}).get("project_id", "")
    tss_info = case.get("tissue_source_site") or {}
    tss_code = tss_info.get("code") or ""
    if not tss_code and submitter_id.startswith("TCGA-") and len(submitter_id.split("-")) >= 2:
        tss_code = submitter_id.split("-")[1]
    tss_name = tss_info.get("name") or ""

    demo = case.get("demographic") or {}
    vital_status = demo.get("vital_status") or ""
    days_to_death = demo.get("days_to_death")
    gender = demo.get("gender") or ""

    diag = _safe_first(case.get("diagnoses")) or {}
    stage = diag.get("ajcc_pathologic_stage") or diag.get("figo_stage") or ""
    primary_diag = diag.get("primary_diagnosis") or ""
    days_to_last_fu = diag.get("days_to_last_follow_up")
    age_at_diag = diag.get("age_at_diagnosis")

    # Compute overall survival time (days) and event indicator (1=Dead, 0=Alive)
    os_event: int | str = ""
    os_days: float | str = ""
    if vital_status.lower() == "dead":
        os_event = 1
        if days_to_death is not None:
            os_days = days_to_death
    elif vital_status.lower() == "alive":
        os_event = 0
        if days_to_last_fu is not None:
            os_days = days_to_last_fu

    sample = _safe_first(case.get("samples")) or {}
    sample_type = sample.get("sample_type") or ""
    sample_submitter_id = sample.get("submitter_id") or ""

    return {
        "case_id": case.get("case_id", ""),
        "patient_id": submitter_id,
        "project_id": project_id,
        "tss_code": tss_code,
        "tss_name": tss_name,
        "gender": gender,
        "age_at_diagnosis_days": "" if age_at_diag is None else age_at_diag,
        "stage": stage,
        "primary_diagnosis": primary_diag,
        "vital_status": vital_status,
        "os_event": os_event,
        "os_days": os_days,
        "sample_type": sample_type,
        "sample_id": sample_submitter_id,
    }


def fetch_tcga_paired(projects: list[str], slide_strategy: str = "Diagnostic Slide") -> list[dict[str, Any]]:
    common_fields = [
        "file_id",
        "file_name",
        "file_size",
        "md5sum",
        "state",
        "cases.case_id",
        "cases.submitter_id",
        "cases.project.project_id",
        "cases.tissue_source_site.code",
        "cases.tissue_source_site.name",
        "cases.demographic.vital_status",
        "cases.demographic.days_to_death",
        "cases.demographic.gender",
        "cases.diagnoses.ajcc_pathologic_stage",
        "cases.diagnoses.figo_stage",
        "cases.diagnoses.primary_diagnosis",
        "cases.diagnoses.days_to_last_follow_up",
        "cases.diagnoses.age_at_diagnosis",
        "cases.samples.sample_type",
        "cases.samples.submitter_id",
    ]

    wsi_filters = {
        "op": "and",
        "content": [
            {"op": "in", "content": {"field": "cases.project.project_id", "value": projects}},
            {"op": "=", "content": {"field": "data_type", "value": "Slide Image"}},
            {"op": "=", "content": {"field": "experimental_strategy", "value": slide_strategy}},
            {"op": "=", "content": {"field": "data_format", "value": "SVS"}},
            {"op": "=", "content": {"field": "access", "value": "open"}},
        ],
    }
    rna_filters = {
        "op": "and",
        "content": [
            {"op": "in", "content": {"field": "cases.project.project_id", "value": projects}},
            {"op": "=", "content": {"field": "data_category", "value": "Transcriptome Profiling"}},
            {"op": "=", "content": {"field": "data_type", "value": "Gene Expression Quantification"}},
            {"op": "=", "content": {"field": "analysis.workflow_type", "value": "STAR - Counts"}},
            {"op": "=", "content": {"field": "cases.samples.sample_type", "value": "Primary Tumor"}},
            {"op": "=", "content": {"field": "access", "value": "open"}},
        ],
    }

    print(f"[GDC] Querying {slide_strategy} WSIs for {projects} ...")
    wsi_hits = gdc_post_files(wsi_filters, common_fields)
    print(f"[GDC]   -> Found {len(wsi_hits)} open SVS diagnostic slide files")

    print(f"[GDC] Querying Primary Tumor STAR-Counts RNA-seq for {projects} ...")
    rna_hits = gdc_post_files(rna_filters, common_fields)
    print(f"[GDC]   -> Found {len(rna_hits)} open STAR-Counts RNA-seq files")

    wsi_by_patient: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for h in wsi_hits:
        meta = extract_case_metadata(h)
        if not meta or not meta["patient_id"]:
            continue
        # Keep only primary tumor diagnostic slides (TCGA sample barcode -01) when available
        fname = h.get("file_name", "")
        if meta["sample_type"] and meta["sample_type"] != "Primary Tumor":
            continue
        wsi_by_patient[meta["patient_id"]].append({"file": h, "meta": meta, "file_name": fname})

    rna_by_patient: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for h in rna_hits:
        meta = extract_case_metadata(h)
        if not meta or not meta["patient_id"]:
            continue
        rna_by_patient[meta["patient_id"]].append({"file": h, "meta": meta})

    paired_patients = sorted(set(wsi_by_patient.keys()) & set(rna_by_patient.keys()))
    print(f"[GDC] Intersected paired patients (WSI + Primary Tumor RNA): {len(paired_patients)}")

    rows: list[dict[str, Any]] = []
    for pid in paired_patients:
        # Deterministically pick primary WSI (prefer DX1, then alphabetical) & primary RNA file
        wsi_candidates = sorted(
            wsi_by_patient[pid],
            key=lambda x: (0 if "DX1" in x["file_name"] else 1, x["file_name"]),
        )
        rna_candidates = sorted(
            rna_by_patient[pid],
            key=lambda x: x["file"].get("file_name", ""),
        )
        w_pick = wsi_candidates[0]
        r_pick = rna_candidates[0]
        meta = r_pick["meta"]
        wf = w_pick["file"]
        rf = r_pick["file"]

        rows.append(
            {
                "patient_id": pid,
                "case_id": meta["case_id"],
                "project_id": meta["project_id"],
                "tss_code": meta["tss_code"],
                "tss_name": meta["tss_name"],
                "stage": meta["stage"],
                "primary_diagnosis": meta["primary_diagnosis"],
                "gender": meta["gender"],
                "age_at_diagnosis_days": meta["age_at_diagnosis_days"],
                "vital_status": meta["vital_status"],
                "os_event": meta["os_event"],
                "os_days": meta["os_days"],
                "n_wsi_slides": len(wsi_candidates),
                "wsi_file_id": wf["file_id"],
                "wsi_file_name": wf["file_name"],
                "wsi_file_size": wf.get("file_size", 0),
                "wsi_md5": wf.get("md5sum", ""),
                "rna_file_id": rf["file_id"],
                "rna_file_name": rf["file_name"],
                "rna_file_size": rf.get("file_size", 0),
                "rna_md5": rf.get("md5sum", ""),
            }
        )
    return rows


def write_outputs(rows: list[dict[str, Any]], out_dir: Path, tag: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not rows:
        print("[WARN] No paired rows found; nothing written.")
        return

    cohort_csv = out_dir / f"{tag}_paired_cohort.csv"
    with cohort_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    wsi_manifest = out_dir / f"{tag}_gdc_wsi_manifest.txt"
    with wsi_manifest.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["id", "filename", "md5", "size", "state"])
        for r in rows:
            w.writerow([r["wsi_file_id"], r["wsi_file_name"], r["wsi_md5"], r["wsi_file_size"], "released"])

    rna_manifest = out_dir / f"{tag}_gdc_rna_manifest.txt"
    with rna_manifest.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["id", "filename", "md5", "size", "state"])
        for r in rows:
            w.writerow([r["rna_file_id"], r["rna_file_name"], r["rna_md5"], r["rna_file_size"], "released"])

    total_wsi_gb = sum(int(r["wsi_file_size"]) for r in rows) / (1024**3)
    total_rna_mb = sum(int(r["rna_file_size"]) for r in rows) / (1024**2)
    tss_counts = Counter(r["tss_code"] for r in rows)
    proj_counts = Counter(r["project_id"] for r in rows)
    stage_counts = Counter(r["stage"] or "Unknown" for r in rows)

    print("\n=== Paired Cohort Summary ===")
    print(f"Projects        : {dict(proj_counts)}")
    print(f"Paired patients : {len(rows)}")
    print(f"Unique TSS sites: {len(tss_counts)} (top 5: {tss_counts.most_common(5)})")
    print(f"Total WSI size  : {total_wsi_gb:.1f} GB")
    print(f"Total RNA size  : {total_rna_mb:.1f} MB")
    print(f"Stages (top 6)  : {stage_counts.most_common(6)}")
    print(f"Saved cohort CSV: {cohort_csv}")
    print(f"Saved WSI manif.: {wsi_manifest}")
    print(f"Saved RNA manif.: {rna_manifest}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch paired TCGA H&E WSI + bulk RNA-seq manifests from GDC.")
    parser.add_argument(
        "--projects",
        nargs="+",
        default=["TCGA-COAD", "TCGA-READ"],
        help="GDC project IDs (e.g., TCGA-COAD TCGA-READ or TCGA-BRCA).",
    )
    parser.add_argument("--tag", default="tcga_crc", help="Output filename prefix.")
    parser.add_argument("--out-dir", default="data/manifests", help="Directory for manifests.")
    args = parser.parse_args()

    rows = fetch_tcga_paired(args.projects)
    write_outputs(rows, Path(args.out_dir), args.tag)


if __name__ == "__main__":
    main()
