#!/usr/bin/env python3
"""Fetch DNA-defined non-saturated CRC molecular endpoints (BRAF, KRAS, TP53, APC, PIK3CA
somatic mutations + TCGA molecular SUBTYPE) for TCGA-COAD/READ and CPTAC-2 via cBioPortal REST API.

Uses strictly sequenced sample lists (`{study}_sequenced`) so unsequenced patients remain NA
(not falsely coded as wild-type 0). Zero transcriptomic leakage.
"""

from __future__ import annotations

import csv
import json
import urllib.request
from pathlib import Path

API = "https://www.cbioportal.org/api"
GENES = {
    "BRAF": 673,
    "KRAS": 3845,
    "TP53": 7157,
    "APC": 324,
    "PIK3CA": 5290,
}
SILENT_TYPES = {"Silent", "Intron", "3'UTR", "5'UTR", "3'Flank", "5'Flank", "IGR", "RNA", "lincRNA"}


def api_json(path: str, payload=None):
    url = f"{API}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Accept": "application/json", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_study_mutations(study_id: str, mut_profile_id: str, target_pids: set[str]):
    # 1. Get sequenced sample list to know exactly which patients were WES-profiled
    slists = api_json(f"/studies/{study_id}/sample-lists")
    seq_list_id = None
    for sl in slists:
        if sl["sampleListId"].endswith("_sequenced"):
            seq_list_id = sl["sampleListId"]
            break
    if seq_list_id is None:
        seq_list_id = f"{study_id}_all"
    sl_obj = api_json(f"/sample-lists/{seq_list_id}")
    seq_samples = set(sl_obj["sampleIds"])

    # Map sampleId -> patientId
    samples_meta = api_json(f"/studies/{study_id}/samples?pageSize=10000")
    s2p = {s["sampleId"]: s["patientId"] for s in samples_meta}
    seq_pids = {s2p[sid] for sid in seq_samples if sid in s2p}

    # 2. Fetch mutations for our 5 driver genes across sequenced samples
    muts = api_json(
        f"/molecular-profiles/{mut_profile_id}/mutations/fetch",
        payload={
            "entrezGeneIds": list(GENES.values()),
            "sampleListId": seq_list_id,
        },
    )
    id2sym = {v: k for k, v in GENES.items()}
    mutated = {g: set() for g in GENES}
    braf_v600e = set()
    for m in muts:
        g = id2sym.get(m.get("entrezGeneId"))
        if g is None:
            continue
        mtype = str(m.get("mutationType", ""))
        if mtype in SILENT_TYPES:
            continue
        pid = m.get("patientId") or s2p.get(m.get("sampleId", ""))
        if pid:
            mutated[g].add(pid)
            if g == "BRAF" and "V600E" in str(m.get("proteinChange", "")):
                braf_v600e.add(pid)

    # 3. Fetch clinical SUBTYPE if available (TCGA)
    subtypes = {}
    try:
        cdata = api_json(
            f"/studies/{study_id}/clinical-data?clinicalDataType=PATIENT&attributeId=SUBTYPE&pageSize=10000"
        )
        for row in cdata:
            if row.get("clinicalAttributeId") == "SUBTYPE":
                subtypes[row["patientId"]] = row["value"]
    except Exception:
        pass

    rows = []
    for pid in sorted(target_pids):
        is_seq = pid in seq_pids
        rec = {
            "patient_id": pid,
            "wes_sequenced": int(is_seq),
            "tcga_subtype": subtypes.get(pid, ""),
        }
        for g in GENES:
            rec[f"{g.lower()}_mut"] = int(pid in mutated[g]) if is_seq else ""
        rec["braf_v600e"] = int(pid in braf_v600e) if is_seq else ""
        rows.append(rec)
    return rows


def summarize(name: str, rows: list[dict]):
    n_seq = sum(r["wes_sequenced"] for r in rows)
    print(f"\n=== {name} (N={len(rows)}, WES sequenced={n_seq}) ===")
    for col in ("kras_mut", "braf_mut", "braf_v600e", "tp53_mut", "apc_mut", "pik3ca_mut"):
        vals = [r[col] for r in rows if r[col] != ""]
        pos = sum(vals)
        print(f"  {col:12s}: {pos:3d}/{len(vals)} ({100.0*pos/max(len(vals),1):5.1f}%)")
    subs = {}
    for r in rows:
        if r["tcga_subtype"]:
            subs[r["tcga_subtype"]] = subs.get(r["tcga_subtype"], 0) + 1
    if subs:
        print("  subtypes    :", subs)


def main():
    root = Path(__file__).resolve().parents[1]
    tcga_pids = {r["patient_id"] for r in csv.DictReader(open(root / "data/manifests/tcga_crc_paired_cohort.csv"))}
    cptac_pids = {r["patient_id"] for r in csv.DictReader(open(root / "data/manifests/cptac_crc_cohort.csv"))}

    tcga_rows = fetch_study_mutations(
        "coadread_tcga_pan_can_atlas_2018",
        "coadread_tcga_pan_can_atlas_2018_mutations",
        tcga_pids,
    )
    cptac_rows = fetch_study_mutations(
        "coad_cptac_2019",
        "coad_cptac_2019_mutations",
        cptac_pids,
    )

    summarize("TCGA-COAD/READ", tcga_rows)
    summarize("CPTAC-2 CRC", cptac_rows)

    for fn, rows in [
        ("tcga_crc_molecular_endpoints.csv", tcga_rows),
        ("cptac_crc_molecular_endpoints.csv", cptac_rows),
    ]:
        out_p = root / "data/manifests" / fn
        with open(out_p, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"[SAVED] {out_p} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
