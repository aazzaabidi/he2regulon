"""Fetch clinical MSI-H vs MSS labels from cBioPortal for TCGA-COAD/READ and CPTAC-COAD
and join them onto our paired manifests.

Standard literature thresholds for TCGA PanCanAtlas:
  - MSI_SCORE_MANTIS >= 0.40 -> MSI-H (1), < 0.40 -> MSS (0)
  - Fallback if MANTIS missing: MSI_SENSOR_SCORE >= 3.5 -> MSI-H (1)
For CPTAC-2 (coad_cptac_2019):
  - MSI_STATUS == 'MSI-H' -> 1, 'MSS' -> 0
"""

from __future__ import annotations

import csv
import json
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path


def fetch_cbioportal_attrs(study: str, clinical_type: str = "SAMPLE") -> list[dict]:
    url = f"https://www.cbioportal.org/api/studies/{study}/clinical-data?clinicalDataType={clinical_type}&projection=SUMMARY"
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "he2regulon/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    out_dir = Path("data/manifests")

    # 1. TCGA-COAD/READ
    tcga_raw = fetch_cbioportal_attrs("coadread_tcga_pan_can_atlas_2018", "SAMPLE")
    tcga_pat = fetch_cbioportal_attrs("coadread_tcga_pan_can_atlas_2018", "PATIENT")
    tcga_map: dict[str, dict[str, str]] = defaultdict(dict)
    for row in tcga_raw + tcga_pat:
        pid = row.get("patientId", "")
        attr = row.get("clinicalAttributeId", "")
        val = row.get("value", "")
        if pid and attr in {"MSI_SCORE_MANTIS", "MSI_SENSOR_SCORE", "SUBTYPE", "ANEUPLOIDY_SCORE"}:
            tcga_map[pid][attr] = val

    with (out_dir / "tcga_crc_paired_cohort.csv").open("r", encoding="utf-8") as f:
        tcga_rows = list(csv.DictReader(f))

    tcga_out = []
    for r in tcga_rows:
        pid = r["patient_id"]
        attrs = tcga_map.get(pid, {})
        mantis = attrs.get("MSI_SCORE_MANTIS", "")
        sensor = attrs.get("MSI_SENSOR_SCORE", "")
        msi_bin: int | str = ""
        if mantis:
            try:
                msi_bin = 1 if float(mantis) >= 0.40 else 0
            except ValueError:
                pass
        elif sensor:
            try:
                msi_bin = 1 if float(sensor) >= 3.5 else 0
            except ValueError:
                pass
        tcga_out.append(
            {
                "patient_id": pid,
                "msi_score_mantis": mantis,
                "msi_sensor_score": sensor,
                "msi_high": msi_bin,
                "pan_can_subtype": attrs.get("SUBTYPE", ""),
            }
        )

    tcga_msi_csv = out_dir / "tcga_crc_msi_labels.csv"
    with tcga_msi_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(tcga_out[0].keys()))
        w.writeheader()
        w.writerows(tcga_out)

    c_tcga = Counter(r["msi_high"] for r in tcga_out)
    print(f"[TCGA-CRC] Joined MSI labels on {len(tcga_out)} patients -> MSI-H={c_tcga[1]}, MSS={c_tcga[0]}, Missing={c_tcga['']}")

    # 2. CPTAC-COAD
    cptac_raw = fetch_cbioportal_attrs("coad_cptac_2019", "SAMPLE")
    cptac_pat = fetch_cbioportal_attrs("coad_cptac_2019", "PATIENT")
    cptac_map: dict[str, dict[str, str]] = defaultdict(dict)
    for row in cptac_raw + cptac_pat:
        pid = row.get("patientId", "")
        attr = row.get("clinicalAttributeId", "")
        val = row.get("value", "")
        if pid and attr in {"MSI_STATUS", "TUMOR_PURITY", "TUMOR_SITE", "CIMP_STATUS"}:
            cptac_map[pid][attr] = val

    with (out_dir / "cptac_crc_cohort.csv").open("r", encoding="utf-8") as f:
        cptac_rows = list(csv.DictReader(f))

    cptac_out = []
    for r in cptac_rows:
        pid = r["patient_id"]
        attrs = cptac_map.get(pid, {})
        ms = attrs.get("MSI_STATUS", "").strip().upper()
        msi_bin = 1 if ms == "MSI-H" else (0 if ms in ("MSS", "MSI-L") else "")
        cptac_out.append(
            {
                "patient_id": pid,
                "msi_status": ms,
                "msi_high": msi_bin,
                "tumor_purity_cptac": attrs.get("TUMOR_PURITY", ""),
            }
        )

    cptac_msi_csv = out_dir / "cptac_crc_msi_labels.csv"
    with cptac_msi_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cptac_out[0].keys()))
        w.writeheader()
        w.writerows(cptac_out)

    c_cptac = Counter(r["msi_high"] for r in cptac_out)
    print(f"[CPTAC-COAD] Joined MSI labels on {len(cptac_out)} patients -> MSI-H={c_cptac[1]}, MSS={c_cptac[0]}, Missing={c_cptac['']}")
    print(f"Saved: {tcga_msi_csv} and {cptac_msi_csv}")


if __name__ == "__main__":
    main()
