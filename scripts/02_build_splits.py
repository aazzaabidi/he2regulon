"""Stage 0b: Generate leak-free TSS-stratified CV splits and a TSS-confounded shortcut audit split.

Reads a paired cohort CSV produced by 01_fetch_paired_manifests.py and outputs:
  - data/splits/<tag>_tss_stratified_5fold.csv   (zero Tissue Source Site overlap across folds)
  - data/splits/<tag>_shortcut_audit_split.csv   (Objective 2 positive-control site-shortcut benchmark)

Also verifies strict zero-leakage assertions on both patient_id and tss_code.
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def parse_stage_binary(stage_str: str) -> int | None:
    """Map AJCC pathologic stage to binary: Early (I/II -> 0) vs Advanced (III/IV -> 1)."""
    s = (stage_str or "").strip().upper()
    if not s or "UNKNOWN" in s or "NOT REPORTED" in s or s == "STAGE X":
        return None
    if s.startswith("STAGE III") or s.startswith("STAGE IV"):
        return 1
    if s.startswith("STAGE I") or s.startswith("STAGE II"):
        return 0
    return None


def make_tss_stratified_folds(
    rows: list[dict[str, Any]],
    label_col: str,
    n_folds: int = 5,
    seed: int = 42,
) -> dict[str, int]:
    """Assign each patient_id to a fold such that all patients from a TSS share one fold
    while balancing both total fold size and positive-class ratio across folds.
    """
    by_tss: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_tss[r["tss_code"]].append(r)

    rng = random.Random(seed)
    # Sort TSS groups largest-first (with deterministic tie-breaking shuffle)
    tss_items = list(by_tss.items())
    rng.shuffle(tss_items)
    tss_items.sort(key=lambda kv: len(kv[1]), reverse=True)

    labeled = [r for r in rows if r[label_col] in (0, 1)]
    global_pos_rate = (
        sum(1 for r in labeled if r[label_col] == 1) / len(labeled) if labeled else 0.5
    )

    fold_total = [0] * n_folds
    fold_labeled = [0] * n_folds
    fold_pos = [0] * n_folds
    tss_to_fold: dict[str, int] = {}

    for tss, group in tss_items:
        g_tot = len(group)
        g_lab = sum(1 for r in group if r[label_col] in (0, 1))
        g_pos = sum(1 for r in group if r[label_col] == 1)

        best_fold = 0
        best_score = float("inf")
        for f in range(n_folds):
            new_tot = fold_total[f] + g_tot
            new_lab = fold_labeled[f] + g_lab
            new_pos = fold_pos[f] + g_pos
            pos_rate = (new_pos / new_lab) if new_lab > 0 else global_pos_rate
            # Minimize combined size imbalance + class-ratio deviation
            size_pen = new_tot / max(1, len(rows) / n_folds)
            rate_pen = abs(pos_rate - global_pos_rate) * 3.0
            score = size_pen + rate_pen
            if score < best_score:
                best_score = score
                best_fold = f

        tss_to_fold[tss] = best_fold
        fold_total[best_fold] += g_tot
        fold_labeled[best_fold] += g_lab
        fold_pos[best_fold] += g_pos

    patient_to_fold = {r["patient_id"]: tss_to_fold[r["tss_code"]] for r in rows}

    # Strict zero-leakage verification
    for f in range(n_folds):
        val_tss = {r["tss_code"] for r in rows if patient_to_fold[r["patient_id"]] == f}
        trn_tss = {r["tss_code"] for r in rows if patient_to_fold[r["patient_id"]] != f}
        assert not (val_tss & trn_tss), f"TSS leakage detected in fold {f}: {val_tss & trn_tss}"

    return patient_to_fold


def make_shortcut_audit_split(
    rows: list[dict[str, Any]],
    label_col: str,
    seed: int = 42,
) -> dict[str, str]:
    """Construct an Objective 2 positive-control shortcut benchmark:
      - 'audit_heldout': ~25% of patients from completely disjoint TSS sites (clean paired audit set)
      - 'train_confounded': remaining TSS sites split into Site Group A (keep label=1 heavily)
        and Site Group B (keep label=0 heavily), inducing strong site-label correlation so a
        standard black-box model learns site/stain shortcuts alongside or instead of biology.
      - 'excluded_confound': dropped samples from training sites to induce confounding
    """
    labeled = [r for r in rows if r[label_col] in (0, 1)]
    by_tss: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in labeled:
        by_tss[r["tss_code"]].append(r)

    rng = random.Random(seed)
    tss_list = sorted(by_tss.keys())
    rng.shuffle(tss_list)

    # Hold out ~25% of labeled patients from disjoint sites for the clean audit cohort
    target_audit = int(0.25 * len(labeled))
    audit_tss: set[str] = set()
    audit_count = 0
    for tss in tss_list:
        if audit_count >= target_audit:
            break
        # Don't put the single largest site into audit so train stays well-populated
        if len(by_tss[tss]) > 0.25 * len(labeled):
            continue
        audit_tss.add(tss)
        audit_count += len(by_tss[tss])

    train_tss = [t for t in tss_list if t not in audit_tss]
    train_tss.sort(key=lambda t: len(by_tss[t]), reverse=True)

    # Partition training sites into two balanced site groups (Group 1 vs Group 0)
    site_group: dict[str, int] = {}
    g_sizes = [0, 0]
    for t in train_tss:
        g = 0 if g_sizes[0] <= g_sizes[1] else 1
        site_group[t] = g
        g_sizes[g] += len(by_tss[t])

    assignments: dict[str, str] = {}
    for r in rows:
        pid = r["patient_id"]
        y = r[label_col]
        if y not in (0, 1):
            assignments[pid] = "unlabeled"
            continue
        tss = r["tss_code"]
        if tss in audit_tss:
            assignments[pid] = "audit_heldout"
        else:
            # Keep 100% of concordant (site_group == y) and only 15% of discordant samples
            if site_group[tss] == y or rng.random() < 0.15:
                assignments[pid] = "train_confounded"
            else:
                assignments[pid] = "excluded_for_confound"

    # Verify zero TSS overlap between train_confounded and audit_heldout
    trn_t = {r["tss_code"] for r in rows if assignments[r["patient_id"]] == "train_confounded"}
    aud_t = {r["tss_code"] for r in rows if assignments[r["patient_id"]] == "audit_heldout"}
    assert not (trn_t & aud_t), "Leakage between train_confounded and audit_heldout!"
    return assignments


def main() -> None:
    parser = argparse.ArgumentParser(description="Build TSS-stratified CV and shortcut audit splits.")
    parser.add_argument("--cohort-csv", default="data/manifests/tcga_crc_paired_cohort.csv")
    parser.add_argument("--tag", default="tcga_crc")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", default="data/splits")
    args = parser.parse_args()

    cohort_path = Path(args.cohort_csv)
    with cohort_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for r in rows:
        sb = parse_stage_binary(r.get("stage", ""))
        r["stage_advanced"] = "" if sb is None else sb

    folds = make_tss_stratified_folds(rows, label_col="stage_advanced", n_folds=args.n_folds, seed=args.seed)
    shortcut = make_shortcut_audit_split(rows, label_col="stage_advanced", seed=args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cv_path = out_dir / f"{args.tag}_tss_stratified_{args.n_folds}fold.csv"
    with cv_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["patient_id", "project_id", "tss_code", "stage", "stage_advanced", "os_event", "os_days", "fold"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fieldnames[:-1]} | {"fold": folds[r["patient_id"]]})

    sc_path = out_dir / f"{args.tag}_shortcut_audit_split.csv"
    with sc_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["patient_id", "project_id", "tss_code", "stage_advanced", "shortcut_split"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fieldnames[:-1]} | {"shortcut_split": shortcut[r["patient_id"]]})

    print(f"=== TSS-Stratified {args.n_folds}-Fold CV Summary (Zero Site Leakage Verified) ===")
    for fold_id in range(args.n_folds):
        f_rows = [r for r in rows if folds[r["patient_id"]] == fold_id]
        f_tss = {r["tss_code"] for r in f_rows}
        f_lab = [r for r in f_rows if r["stage_advanced"] in (0, 1)]
        f_pos = sum(1 for r in f_lab if r["stage_advanced"] == 1)
        rate = (100.0 * f_pos / len(f_lab)) if f_lab else 0.0
        print(
            f"  Fold {fold_id}: {len(f_rows):3d} patients | {len(f_tss):2d} TSS sites | "
            f"labeled={len(f_lab):3d} | Stage III/IV={f_pos:2d} ({rate:4.1f}%)"
        )

    sc_counts = Counter(shortcut.values())
    print("\n=== Objective 2 Shortcut Audit Split Summary ===")
    for split_name in ["train_confounded", "audit_heldout", "excluded_for_confound", "unlabeled"]:
        sub = [r for r in rows if shortcut[r["patient_id"]] == split_name]
        pos = sum(1 for r in sub if r["stage_advanced"] == 1)
        tss_n = len({r["tss_code"] for r in sub})
        print(f"  {split_name:22s}: {sc_counts[split_name]:3d} patients | {tss_n:2d} TSS sites | Stage III/IV={pos:3d}")

    print(f"\nSaved CV splits      : {cv_path}")
    print(f"Saved shortcut splits: {sc_path}")


if __name__ == "__main__":
    main()
