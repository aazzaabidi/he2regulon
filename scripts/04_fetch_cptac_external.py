"""Stage 1 External: Fetch CPTAC-2/CPTAC-3 Colorectal RNA-seq from GDC & score zero-shot TF regulons.

Crucially, CPTAC gene expression is standardized strictly using the TCGA training-fold anchors
(train_gene_mu, train_gene_sd, active_genes, tf_names) saved in data/processed/tcga_crc_stage1_fold*.npz,
guaranteeing zero test-cohort leakage during external validation.

Matching pathology WSIs for these exact PatientIDs are hosted openly on NCI Imaging Data Commons (IDC)
under collection 'cptac_coad' (downloadable via `idc-index` in scripts/05_extract_wsi_features.py).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

GDC_FILES_URL = "https://api.gdc.cancer.gov/files"
GDC_BATCH_URL = "https://api.gdc.cancer.gov/data"
GDC_DATA_URL = "https://api.gdc.cancer.gov/data/{file_id}"


def gdc_post_files(filters: dict[str, Any], fields: list[str], size: int = 2000) -> list[dict[str, Any]]:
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
        req = urllib.request.Request(
            GDC_FILES_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "he2regulon/0.1"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        page = body["data"]["hits"]
        hits.extend(page)
        if len(hits) >= body["data"]["pagination"]["total"] or not page:
            break
        offset += len(page)
    return hits


def _first(x: Any, default: Any = None) -> Any:
    return x[0] if isinstance(x, list) and x else default


def parse_stage_binary(stage_str: str) -> str | int:
    s = (stage_str or "").strip().upper()
    if not s or "UNKNOWN" in s or "NOT REPORTED" in s or s == "STAGE X":
        return ""
    if s.startswith("STAGE III") or s.startswith("STAGE IV"):
        return 1
    if s.startswith("STAGE I") or s.startswith("STAGE II"):
        return 0
    return ""


def download_single_rna(file_id: str, dest: Path, max_retries: int = 4) -> tuple[str, bool, str]:
    if dest.exists() and dest.stat().st_size > 10_000:
        return file_id, True, "cached"
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = GDC_DATA_URL.format(file_id=file_id)
    last_err = ""
    for attempt in range(max_retries):
        req = urllib.request.Request(url, headers={"User-Agent": "he2regulon/0.2"})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            tmp = dest.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return file_id, True, "downloaded"
        except Exception as exc:
            last_err = str(exc)
            time.sleep(2.0 * (2**attempt))
    return file_id, False, last_err


def download_gdc_rna_batch(
    tasks: list[tuple[str, Path]],
    batch_size: int = 60,
    max_retries: int = 4,
    desc: str = "Batch-downloading CPTAC RNA",
) -> dict[str, tuple[bool, str]]:
    """Download GDC STAR-Counts TSVs in compressed .tar.gz batches via POST /data."""
    results: dict[str, tuple[bool, str]] = {}
    pending: list[tuple[str, Path]] = []
    for fid, dest in tasks:
        if dest.exists() and dest.stat().st_size > 10_000:
            results[fid] = (True, "cached")
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            pending.append((fid, dest))

    if not pending:
        return results

    chunks = [pending[i : i + batch_size] for i in range(0, len(pending), batch_size)]
    for c_idx, chunk in enumerate(tqdm(chunks, desc=f"{desc} ({len(pending)} files in {len(chunks)} batches)")):
        if len(chunk) == 1:
            fid, dest = chunk[0]
            _, ok, msg = download_single_rna(fid, dest, max_retries=max_retries)
            results[fid] = (ok, msg)
            continue

        fid_to_dest = {fid: dest for fid, dest in chunk}
        payload = json.dumps({"ids": list(fid_to_dest.keys())}).encode("utf-8")
        last_err = ""
        for attempt in range(max_retries):
            tmp_tar = Path(tempfile.gettempdir()) / f"gdc_cptac_batch_{c_idx}_{attempt}.tar.gz"
            try:
                req = urllib.request.Request(
                    GDC_BATCH_URL,
                    data=payload,
                    headers={"Content-Type": "application/json", "User-Agent": "he2regulon/0.2"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=300) as resp, tmp_tar.open("wb") as out:
                    shutil.copyfileobj(resp, out, length=1024 * 1024)
                with tarfile.open(tmp_tar, mode="r:*") as tf:
                    for member in tf.getmembers():
                        if not member.isfile():
                            continue
                        parts = Path(member.name).parts
                        fid = parts[0] if parts else ""
                        if fid not in fid_to_dest:
                            continue
                        dest = fid_to_dest[fid]
                        src_f = tf.extractfile(member)
                        if src_f is None:
                            continue
                        tmp_dst = dest.with_suffix(".tmp")
                        with src_f, tmp_dst.open("wb") as dst_f:
                            shutil.copyfileobj(src_f, dst_f, length=1024 * 1024)
                        tmp_dst.replace(dest)
                        results[fid] = (True, "batch")
                break
            except Exception as exc:
                last_err = str(exc)
                time.sleep(2.5 * (2**attempt))
            finally:
                if tmp_tar.exists():
                    tmp_tar.unlink(missing_ok=True)

        for fid, dest in chunk:
            if fid not in results or not results[fid][0]:
                _, ok, msg = download_single_rna(fid, dest, max_retries=3)
                results[fid] = (ok, msg if ok else f"batch_err={last_err}; single_err={msg}")
        time.sleep(0.5)

    return results


def parse_star_counts_tpm(tsv_path: Path) -> dict[str, float]:
    sums: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    with tsv_path.open("r", encoding="utf-8") as f:
        header: list[str] | None = None
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if header is None:
                header = parts
                idx_name = header.index("gene_name")
                idx_type = header.index("gene_type")
                idx_tpm = header.index("tpm_unstranded")
                continue
            if len(parts) <= idx_tpm or parts[0].startswith("N_") or parts[idx_type] != "protein_coding":
                continue
            gname = parts[idx_name].strip()
            if not gname:
                continue
            try:
                tpm = float(parts[idx_tpm])
            except ValueError:
                continue
            sums[gname] += math.log2(tpm + 1.0)
            counts[gname] += 1
    return {g: sums[g] / counts[g] for g in sums}


def load_collectri_edges(path: Path) -> dict[str, dict[str, float]]:
    net: dict[str, dict[str, float]] = defaultdict(dict)
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            tf = (row.get("source_genesymbol") or "").strip()
            tgt = (row.get("target_genesymbol") or "").strip()
            if not tf or not tgt or tf == tgt or "_" in tf or "COMPLEX:" in tf:
                continue
            is_stim = row.get("is_stimulation") in ("1", "True", "true")
            is_inhib = row.get("is_inhibition") in ("1", "True", "true")
            mor = -1.0 if (is_inhib and not is_stim) else 1.0
            net[tf][tgt] = mor
    return net


def run_ulm_vectorized(X_z: np.ndarray, W: np.ndarray) -> np.ndarray:
    G = X_z.shape[1]
    Xc = X_z - X_z.mean(axis=1, keepdims=True)
    Wc = W - W.mean(axis=0, keepdims=True)
    denom = np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True) @ np.linalg.norm(Wc, axis=0, keepdims=True), 1e-12)
    r = np.clip((Xc @ Wc) / denom, -0.999999, 0.999999)
    return r * np.sqrt((G - 2.0) / (1.0 - r * r))


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch CPTAC colorectal RNA-seq & score zero-shot TCGA-anchored regulons.")
    parser.add_argument("--tcga-tag", default="tcga_crc")
    parser.add_argument("--tag", default="cptac_crc")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    fields = [
        "file_id",
        "file_name",
        "file_size",
        "md5sum",
        "cases.case_id",
        "cases.submitter_id",
        "cases.project.project_id",
        "cases.primary_site",
        "cases.demographic.vital_status",
        "cases.demographic.days_to_death",
        "cases.demographic.gender",
        "cases.diagnoses.ajcc_pathologic_stage",
        "cases.diagnoses.primary_diagnosis",
        "cases.diagnoses.days_to_last_follow_up",
        "cases.samples.sample_type",
    ]
    flt = {
        "op": "and",
        "content": [
            {"op": "in", "content": {"field": "cases.project.project_id", "value": ["CPTAC-2", "CPTAC-3"]}},
            {"op": "in", "content": {"field": "cases.primary_site", "value": ["Colon", "Rectosigmoid junction", "Rectum"]}},
            {"op": "=", "content": {"field": "data_category", "value": "Transcriptome Profiling"}},
            {"op": "=", "content": {"field": "data_type", "value": "Gene Expression Quantification"}},
            {"op": "=", "content": {"field": "analysis.workflow_type", "value": "STAR - Counts"}},
            {"op": "=", "content": {"field": "cases.samples.sample_type", "value": "Primary Tumor"}},
            {"op": "=", "content": {"field": "access", "value": "open"}},
        ],
    }

    print("[CPTAC] Querying GDC for open Primary Tumor colorectal STAR-Counts RNA-seq ...")
    hits = gdc_post_files(flt, fields)
    print(f"[CPTAC] Found {len(hits)} files")

    by_patient: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for h in hits:
        case = _first(h.get("cases")) or {}
        pid = case.get("submitter_id", "")
        if not pid:
            continue
        by_patient[pid].append(h)

    rows: list[dict[str, Any]] = []
    for pid in sorted(by_patient.keys()):
        h = sorted(by_patient[pid], key=lambda x: x.get("file_name", ""))[0]
        case = _first(h.get("cases")) or {}
        demo = case.get("demographic") or {}
        diag = _first(case.get("diagnoses")) or {}
        stage = diag.get("ajcc_pathologic_stage") or ""
        rows.append(
            {
                "patient_id": pid,
                "case_id": case.get("case_id", ""),
                "project_id": (case.get("project") or {}).get("project_id", ""),
                "primary_site": case.get("primary_site", ""),
                "idc_collection": "cptac_coad",
                "stage": stage,
                "stage_advanced": parse_stage_binary(stage),
                "primary_diagnosis": diag.get("primary_diagnosis") or "",
                "gender": demo.get("gender") or "",
                "vital_status": demo.get("vital_status") or "",
                "rna_file_id": h["file_id"],
                "rna_file_name": h["file_name"],
                "rna_file_size": h.get("file_size", 0),
                "rna_md5": h.get("md5sum", ""),
            }
        )

    man_dir = Path("data/manifests")
    man_dir.mkdir(parents=True, exist_ok=True)
    cohort_csv = man_dir / f"{args.tag}_cohort.csv"
    with cohort_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"[CPTAC] Unique Primary Tumor patients: {len(rows)} | Projects: {dict(Counter(r['project_id'] for r in rows))}")
    print(f"[CPTAC] Stages: {Counter(r['stage'] or 'Unknown' for r in rows).most_common(6)}")
    print(f"[CPTAC] Saved manifest -> {cohort_csv}")

    # Batch-download RNA-seq files via GDC POST /data (.tar.gz archives)
    rna_dir = Path("data/raw/cptac_rna_star")
    tasks = [(r["rna_file_id"], rna_dir / f"{r['patient_id']}_{r['rna_file_id']}.tsv") for r in rows]
    dl_status = download_gdc_rna_batch(tasks, batch_size=60, max_retries=4, desc="Batch-downloading CPTAC RNA")
    ok_rows: list[tuple[dict[str, Any], Path]] = []
    for (fid, path), r in zip(tasks, rows):
        ok, msg = dl_status.get(fid, (False, "missing"))
        if ok:
            ok_rows.append((r, path))
        else:
            print(f"[WARN] Failed {r['patient_id']} ({fid}): {msg}")

    ok_rows.sort(key=lambda x: x[0]["patient_id"])
    print(f"[CPTAC] Parsing {len(ok_rows)} STAR-Counts TSVs ...")
    sample_dicts = [parse_star_counts_tpm(p) for _, p in tqdm(ok_rows, desc="Parsing CPTAC TPM")]
    cptac_pids = [r["patient_id"] for r, _ in ok_rows]

    # Cache CPTAC expression aligned to common genes
    common_genes = sorted(set.intersection(*(set(d.keys()) for d in sample_dicts)))
    X_cptac_all = np.zeros((len(ok_rows), len(common_genes)), dtype=np.float32)
    for i, d in enumerate(sample_dicts):
        X_cptac_all[i, :] = [d[g] for g in common_genes]

    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    expr_cache = out_dir / f"{args.tag}_expr_log2tpm.npz"
    np.savez_compressed(
        expr_cache,
        patient_ids=np.array(cptac_pids),
        gene_names=np.array(common_genes),
        X_log2tpm=X_cptac_all,
    )
    print(f"[CPTAC] Cached expression ({X_cptac_all.shape[0]} x {X_cptac_all.shape[1]}) -> {expr_cache}")

    # Score zero-shot TF regulons strictly anchored to each TCGA fold's training statistics
    net = load_collectri_edges(Path("data/prior/collectri_human.tsv"))
    tcga_fold_files = sorted(out_dir.glob(f"{args.tcga_tag}_stage1_fold*.npz"))
    assert tcga_fold_files, f"No TCGA stage1 fold files found matching {args.tcga_tag}_stage1_fold*.npz"

    for tf_file in tcga_fold_files:
        tcga = np.load(tf_file, allow_pickle=False)
        vf = int(tcga["val_fold"])
        active_genes = [str(g) for g in tcga["active_genes"]]
        mu_train = tcga["train_gene_mu"].astype(np.float32)
        sd_train = tcga["train_gene_sd"].astype(np.float32)
        top_tfs = [str(t) for t in tcga["tf_names"]]

        # Align CPTAC samples strictly onto TCGA's training active_genes order
        X_aligned = np.zeros((len(ok_rows), len(active_genes)), dtype=np.float32)
        for i, d in enumerate(sample_dicts):
            X_aligned[i, :] = [d.get(g, 0.0) for g in active_genes]

        # Zero-shot standardization using ONLY TCGA training-fold mean & std!
        X_z = (X_aligned - mu_train[None, :]) / sd_train[None, :]

        gene_to_idx = {g: idx for idx, g in enumerate(active_genes)}
        w_cols = []
        for tf in top_tfs:
            col = np.zeros(len(active_genes), dtype=np.float32)
            for g, mor in net.get(tf, {}).items():
                if g in gene_to_idx:
                    col[gene_to_idx[g]] = mor
            w_cols.append(col)
        W_top = np.stack(w_cols, axis=1)
        T_cptac = run_ulm_vectorized(X_z, W_top)

        out_npz = out_dir / f"{args.tag}_zeroshot_from_{args.tcga_tag}_fold{vf}.npz"
        np.savez_compressed(
            out_npz,
            patient_ids=np.array(cptac_pids),
            tf_names=np.array(top_tfs),
            regulon_scores=T_cptac.astype(np.float32),
            anchored_tcga_fold=np.int32(vf),
        )
        out_csv = out_dir / f"{args.tag}_regulons_zeroshot_fold{vf}.csv"
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["patient_id"] + top_tfs)
            for pid, vals in zip(cptac_pids, T_cptac):
                w.writerow([pid] + [f"{v:.4f}" for v in vals])

        print(
            f"[CPTAC Zero-Shot <- TCGA Fold {vf}] {T_cptac.shape[0]} patients x {T_cptac.shape[1]} TFs | "
            f"score mean={T_cptac.mean():.3f}, std={T_cptac.std():.3f} -> {out_npz.name}"
        )

    print("\n=== CPTAC External Zero-Shot Stage 1 Complete ===")


if __name__ == "__main__":
    main()
