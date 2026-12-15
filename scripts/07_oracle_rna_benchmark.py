"""Phase A — Real Oracle RNA Benchmark & 200-Bootstrap Stability Analysis (Points 1, 2, 3 & 8).

Runs directly on cached TCGA-CRC (608 patients, 5-fold TSS-CV) and CPTAC-COAD (106 patients,
zero-shot external) without needing GPU or sklearn (exact FISTA ElasticNet logistic regression
in vectorized NumPy).

Evaluates two real non-circular clinical/genomic endpoints:
  1. MSI-H vs. MSS (TCGA n=575, CPTAC n=105)
  2. Advanced Stage III/IV vs. Early Stage I/II (TCGA n=494, CPTAC n=99)

Compares 5 representations on identical leak-free TSS folds:
  - 100 Frozen CollecTRI TFs (zscore_anchored)
  -  20 Hierarchical TF Modules (zscore_anchored)
  - 100 Frozen CollecTRI TFs (rank_ulm)
  -  20 Hierarchical TF Modules (rank_ulm)
  - 100 Matched Random-Gene Null Regulons (Point 2 Null Control)

And runs 200 patient bootstraps to quantify sign stability (>90% criterion, Point 1)
for both TF-level and Module-level weights.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = y_true.astype(np.int32)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    # Handle ties by average rank
    sorted_s = y_score[order]
    i = 0
    n = len(sorted_s)
    while i < n:
        j = i
        while j + 1 < n and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_r
        i = j + 1
    sum_pos_ranks = float(ranks[y == 1].sum())
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def compute_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = y_true.astype(np.int32)
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1)
    prec = tp / np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    return float(prec[y_sorted == 1].sum() / n_pos)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_elasticnet_logreg(
    X: np.ndarray,
    y: np.ndarray,
    l2: float = 1.0,
    l1: float = 0.02,
    max_iter: int = 300,
    balanced: bool = True,
) -> tuple[np.ndarray, float]:
    """FISTA proximal gradient solver for weighted ElasticNet logistic regression."""
    N, D = X.shape
    y_f = y.astype(np.float64)
    if balanced:
        pos = max(1.0, float((y == 1).sum()))
        neg = max(1.0, float((y == 0).sum()))
        sw = np.where(y == 1, N / (2.0 * pos), N / (2.0 * neg))
    else:
        sw = np.ones(N, dtype=np.float64)
    sw = sw / sw.sum()

    Xf = X.astype(np.float64)
    # Lipschitz constant upper bound for smooth part: 0.25 * max_eig(X^T diag(sw) X) + l2
    Xw = Xf * np.sqrt(sw)[:, None]
    s_max = float(np.linalg.norm(Xw, ord=2))
    L = 0.25 * (s_max * s_max) + l2 + 1e-6
    step = 1.0 / L

    w = np.zeros(D, dtype=np.float64)
    b = 0.0
    w_y = w.copy()
    b_y = b
    t = 1.0

    for _ in range(max_iter):
        logits = Xf @ w_y + b_y
        p = _sigmoid(logits)
        diff = (p - y_f) * sw
        grad_w = Xf.T @ diff + l2 * w_y
        grad_b = float(diff.sum())

        w_next_raw = w_y - step * grad_w
        # Soft-thresholding for L1
        thresh = step * l1
        w_next = np.sign(w_next_raw) * np.maximum(np.abs(w_next_raw) - thresh, 0.0)
        b_next = b_y - step * grad_b

        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        mom = (t - 1.0) / t_next
        w_y = w_next + mom * (w_next - w)
        b_y = b_next + mom * (b_next - b)
        if np.max(np.abs(w_next - w)) < 1e-6 and abs(b_next - b) < 1e-6:
            w, b = w_next, b_next
            break
        w, b, t = w_next, b_next, t_next

    return w, b


def predict_proba(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    return _sigmoid(X.astype(np.float64) @ w + b)


def load_labels(task: str) -> tuple[dict[str, int], dict[str, int]]:
    man_dir = Path("data/manifests")
    tcga_y: dict[str, int] = {}
    cptac_y: dict[str, int] = {}

    if task == "msi_high":
        with (man_dir / "tcga_crc_msi_labels.csv").open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["msi_high"] in ("0", "1"):
                    tcga_y[r["patient_id"]] = int(r["msi_high"])
        with (man_dir / "cptac_crc_msi_labels.csv").open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["msi_high"] in ("0", "1"):
                    cptac_y[r["patient_id"]] = int(r["msi_high"])
    elif task == "stage_advanced":
        with (Path("data/splits/tcga_crc_tss_stratified_5fold.csv")).open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["stage_advanced"] in ("0", "1"):
                    tcga_y[r["patient_id"]] = int(r["stage_advanced"])
        with (man_dir / "cptac_crc_cohort.csv").open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["stage_advanced"] in ("0", "1"):
                    cptac_y[r["patient_id"]] = int(r["stage_advanced"])
    else:
        raise ValueError(f"Unknown task: {task}")
    return tcga_y, cptac_y


def evaluate_representation(
    fold_bundles: list[dict[str, Any]],
    key_tcga: str,
    key_cptac: str,
    tcga_y_map: dict[str, int],
    cptac_y_map: dict[str, int],
    l2_grid: tuple[float, ...] = (0.1, 0.5, 2.0, 10.0),
    l1_ratio: float = 0.02,
) -> dict[str, Any]:
    """Strict 5-fold TSS-stratified OOF evaluation + Zero-Shot CPTAC ensemble evaluation."""
    tcga_pids = [str(p) for p in fold_bundles[0]["tcga_patient_ids"]]
    cptac_pids = [str(p) for p in fold_bundles[0]["cptac_patient_ids"]]
    folds = fold_bundles[0]["tcga_folds"].astype(np.int32)

    tcga_labeled_mask = np.array([p in tcga_y_map for p in tcga_pids], dtype=bool)
    y_tcga_all = np.array([tcga_y_map.get(p, -1) for p in tcga_pids], dtype=np.int32)

    cptac_labeled_mask = np.array([p in cptac_y_map for p in cptac_pids], dtype=bool)
    y_cptac = np.array([cptac_y_map[p] for p in cptac_pids if p in cptac_y_map], dtype=np.int32)

    oof_preds = np.zeros(len(tcga_pids), dtype=np.float64)
    cptac_fold_preds = []
    fold_aurocs = []

    for b in fold_bundles:
        vf = int(b["val_fold"])
        X_t = b[key_tcga].astype(np.float64)
        X_c = b[key_cptac].astype(np.float64)

        tr_mask = (folds != vf) & tcga_labeled_mask
        va_mask = (folds == vf) & tcga_labeled_mask

        # Standardize feature matrix strictly on training fold
        mu = X_t[tr_mask].mean(axis=0, keepdims=True)
        sd = np.maximum(X_t[tr_mask].std(axis=0, keepdims=True), 1e-6)
        X_tr = (X_t[tr_mask] - mu) / sd
        X_va = (X_t[va_mask] - mu) / sd
        X_cp = (X_c[cptac_labeled_mask] - mu) / sd
        y_tr = y_tcga_all[tr_mask]
        y_va = y_tcga_all[va_mask]

        # Inner TSS-fold tuning of l2 strictly inside training folds
        tr_folds = folds[tr_mask]
        inner_fids = sorted(set(int(x) for x in tr_folds))
        best_l2, best_inner_auc = l2_grid[0], -1.0
        for l2 in l2_grid:
            inner_preds = np.zeros(len(y_tr), dtype=np.float64)
            for inf in inner_fids:
                itr = tr_folds != inf
                iva = tr_folds == inf
                w_in, b_in = fit_elasticnet_logreg(X_tr[itr], y_tr[itr], l2=l2, l1=l2 * l1_ratio, max_iter=200)
                inner_preds[iva] = predict_proba(X_tr[iva], w_in, b_in)
            auc_in = compute_auroc(y_tr, inner_preds)
            if auc_in > best_inner_auc:
                best_inner_auc = auc_in
                best_l2 = l2

        w, bias = fit_elasticnet_logreg(X_tr, y_tr, l2=best_l2, l1=best_l2 * l1_ratio, max_iter=300)
        p_va = predict_proba(X_va, w, bias)
        oof_preds[va_mask] = p_va
        fold_aurocs.append(compute_auroc(y_va, p_va))
        cptac_fold_preds.append(predict_proba(X_cp, w, bias))

    oof_auroc = compute_auroc(y_tcga_all[tcga_labeled_mask], oof_preds[tcga_labeled_mask])
    oof_auprc = compute_auprc(y_tcga_all[tcga_labeled_mask], oof_preds[tcga_labeled_mask])

    cptac_ens = np.mean(cptac_fold_preds, axis=0)
    cptac_auroc = compute_auroc(y_cptac, cptac_ens)
    cptac_auprc = compute_auprc(y_cptac, cptac_ens)

    return {
        "tcga_oof_auroc": round(oof_auroc, 4),
        "tcga_fold_auroc_mean": round(float(np.mean(fold_aurocs)), 4),
        "tcga_fold_auroc_sd": round(float(np.std(fold_aurocs)), 4),
        "tcga_oof_auprc": round(oof_auprc, 4),
        "cptac_zeroshot_auroc": round(cptac_auroc, 4),
        "cptac_zeroshot_auprc": round(cptac_auprc, 4),
    }


def bootstrap_sign_stability(
    X_raw: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    n_boot: int = 200,
    l2: float = 2.0,
    l1_ratio: float = 0.02,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Point 1 Criterion: 200 patient bootstraps reporting weight sign stability (>90% threshold)."""
    rng = np.random.default_rng(seed)
    N, D = X_raw.shape
    mu = X_raw.mean(axis=0, keepdims=True)
    sd = np.maximum(X_raw.std(axis=0, keepdims=True), 1e-6)
    X = (X_raw - mu) / sd

    W_boot = np.zeros((n_boot, D), dtype=np.float64)
    ranks_boot = np.zeros((n_boot, D), dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, N, size=N)
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        wb, _ = fit_elasticnet_logreg(X[idx], yb, l2=l2, l1=l2 * l1_ratio, max_iter=200)
        W_boot[b] = wb
        # Rank by |weight| (1 = largest)
        order = np.argsort(-np.abs(wb))
        r = np.empty(D, dtype=np.float64)
        r[order] = np.arange(1, D + 1, dtype=np.float64)
        ranks_boot[b] = r

    results = []
    for k, name in enumerate(feature_names):
        wk = W_boot[:, k]
        p_pos = float((wk > 1e-6).mean())
        p_neg = float((wk < -1e-6).mean())
        sign_stab = max(p_pos, p_neg)
        direction = "+" if p_pos >= p_neg else "-"
        results.append(
            {
                "feature": name,
                "mean_weight": round(float(wk.mean()), 4),
                "sd_weight": round(float(wk.std()), 4),
                "direction": direction,
                "sign_stability_pct": round(100.0 * sign_stab, 1),
                "median_rank": round(float(np.median(ranks_boot[:, k])), 1),
                "passes_90pct": sign_stab >= 0.90,
            }
        )
    results.sort(key=lambda d: (-d["sign_stability_pct"], -abs(d["mean_weight"])))
    return results


def main() -> None:
    proc_dir = Path("data/processed")
    fold_bundles = [
        dict(np.load(proc_dir / f"stage1_v2_fold{f}.npz", allow_pickle=False))
        for f in range(5)
    ]

    out_dir = Path("results/phaseA_oracle_benchmark")
    out_dir.mkdir(parents=True, exist_ok=True)

    reps = [
        ("100 CollecTRI TFs (zscore)", "tcga_tf_z", "cptac_tf_z"),
        ("20 TF Modules (zscore)", "tcga_mod_z", "cptac_mod_z"),
        ("100 CollecTRI TFs (rank-ULM)", "tcga_tf_rank", "cptac_tf_rank"),
        ("20 TF Modules (rank-ULM)", "tcga_mod_rank", "cptac_mod_rank"),
        ("100 Random Nulls (zscore)", "tcga_null_z", "cptac_null_z"),
    ]

    all_summary: dict[str, Any] = {}
    for task in ["msi_high", "stage_advanced"]:
        tcga_y_map, cptac_y_map = load_labels(task)
        print(f"\n============================================================")
        print(f"ORACLE RNA BENCHMARK — TASK: {task.upper()}")
        print(f"============================================================")
        print(f"{'Representation':32s} | {'TCGA OOF AUROC':14s} | {'TCGA Fold Mean±SD':17s} | {'CPTAC 0-Shot AUROC':18s} | {'CPTAC AUPRC':11s}")
        print("-" * 105)

        task_res: dict[str, Any] = {}
        for label, kt, kc in reps:
            m = evaluate_representation(fold_bundles, kt, kc, tcga_y_map, cptac_y_map)
            task_res[label] = m
            print(
                f"{label:32s} | {m['tcga_oof_auroc']:14.4f} | "
                f"{m['tcga_fold_auroc_mean']:.4f} ± {m['tcga_fold_auroc_sd']:.4f}   | "
                f"{m['cptac_zeroshot_auroc']:18.4f} | {m['cptac_zeroshot_auprc']:11.4f}"
            )

        # 200-Bootstrap Sign Stability on TCGA labeled cohort (rank-ULM for TFs & Modules)
        b0 = fold_bundles[0]
        pids = [str(p) for p in b0["tcga_patient_ids"]]
        mask = np.array([p in tcga_y_map for p in pids], dtype=bool)
        y_vec = np.array([tcga_y_map[p] for p in pids if p in tcga_y_map], dtype=np.int32)
        tf_names = [str(t) for t in b0["tf_names"]]
        mod_members = json.loads(str(b0["modules_rank_json"]))
        mod_names = [f"MOD_{i:02d} ({','.join(m[:3])})" for i, m in enumerate(mod_members)]

        tf_boot = bootstrap_sign_stability(b0["tcga_tf_rank"][mask], y_vec, tf_names, n_boot=200, l2=2.0)
        mod_boot = bootstrap_sign_stability(b0["tcga_mod_rank"][mask], y_vec, mod_names, n_boot=200, l2=1.0)

        n_tf_stable = sum(1 for d in tf_boot if d["passes_90pct"])
        n_mod_stable = sum(1 for d in mod_boot if d["passes_90pct"])

        print(f"\n[Point 1 Bootstrap Stability — {task} (200 resamples, >90% sign stability)]")
        print(f"  Stable TFs (>90%)     : {n_tf_stable} / {len(tf_names)}")
        for d in tf_boot[:8]:
            mark = "PASS" if d["passes_90pct"] else "    "
            print(f"    [{mark}] {d['feature']:10s} dir={d['direction']} w={d['mean_weight']:+.3f} ± {d['sd_weight']:.3f} | stab={d['sign_stability_pct']:5.1f}% | med_rank={d['median_rank']:.1f}")
        print(f"  Stable Modules (>90%) : {n_mod_stable} / {len(mod_names)}")
        for d in mod_boot[:5]:
            mark = "PASS" if d["passes_90pct"] else "    "
            print(f"    [{mark}] {d['feature']:32s} dir={d['direction']} w={d['mean_weight']:+.3f} | stab={d['sign_stability_pct']:5.1f}%")

        # Save bootstrap CSVs
        for fname, rows in [(f"{task}_tf_bootstrap200.csv", tf_boot), (f"{task}_module_bootstrap200.csv", mod_boot)]:
            with (out_dir / fname).open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

        all_summary[task] = {
            "benchmark": task_res,
            "n_stable_tfs_90pct": n_tf_stable,
            "n_stable_modules_90pct": n_mod_stable,
            "top_tfs": tf_boot[:10],
            "top_modules": mod_boot[:8],
        }

    summary_path = out_dir / "oracle_benchmark_summary.json"
    summary_path.write_text(json.dumps(all_summary, indent=2), encoding="utf-8")
    print(f"\nSaved complete Phase A Oracle Benchmark -> {summary_path}")


if __name__ == "__main__":
    main()
