"""Stage 1: Download CollecTRI prior network + GDC STAR-Counts RNA-seq and score TF regulons (ULM).

Implements exact reference-anchored univariate linear modeling (ULM, equivalent to decoupleR)
in vectorized NumPy so it runs cleanly on any Python environment without heavy binary installs.

Usage:
  # Quick live verification on 30 patients across folds (~15s):
  python scripts/03_download_rna_and_score_regulons.py --max-samples 30

  # Full cohort download & scoring (all 609 paired patients):
  python scripts/03_download_rna_and_score_regulons.py --max-samples 0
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
from collections import defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

OMNIPATH_COLLECTRI_URL = (
    "https://omnipathdb.org/interactions"
    "?datasets=collectri&organisms=9606&genesymbols=1&fields=sources,references,curation_effort"
)
GDC_BATCH_URL = "https://api.gdc.cancer.gov/data"
GDC_DATA_URL = "https://api.gdc.cancer.gov/data/{file_id}"


def download_collectri(out_path: Path) -> Path:
    """Download human CollecTRI signed TF-target network from OmniPath if not cached."""
    if out_path.exists() and out_path.stat().st_size > 100_000:
        print(f"[Prior] Using cached CollecTRI network: {out_path}")
        return out_path

    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Prior] Downloading human CollecTRI network from OmniPath ...")
    req = urllib.request.Request(OMNIPATH_COLLECTRI_URL, headers={"User-Agent": "he2regulon/0.1"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        raw = resp.read()
    out_path.write_bytes(raw)
    print(f"[Prior] Saved {len(raw)/1e6:.2f} MB -> {out_path}")
    return out_path


def load_collectri_edges(path: Path, exclude_complexes: bool = True) -> dict[str, dict[str, float]]:
    """Parse OmniPath CollecTRI TSV into {tf: {target_gene: +1.0 or -1.0}}.

    When exclude_complexes=True, drops combinatorial heterodimer entries containing '_'
    (e.g., NFKB1_RELA, NFKB2_RELB) that share redundant target sets with monomer TFs.
    """
    net: dict[str, dict[str, float]] = defaultdict(dict)
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            tf = (row.get("source_genesymbol") or "").strip()
            tgt = (row.get("target_genesymbol") or "").strip()
            if not tf or not tgt or tf == tgt:
                continue
            if exclude_complexes and ("_" in tf or "COMPLEX:" in tf):
                continue
            is_stim = row.get("is_stimulation") in ("1", "True", "true")
            is_inhib = row.get("is_inhibition") in ("1", "True", "true")
            if is_stim and not is_inhib:
                mor = 1.0
            elif is_inhib and not is_stim:
                mor = -1.0
            else:
                mor = 1.0
            net[tf][tgt] = mor
    return net


def download_single_rna(file_id: str, dest: Path, max_retries: int = 4) -> tuple[str, bool, str]:
    """Download a single GDC STAR-Counts TSV file with retry/backoff if not already cached."""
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
    batch_size: int = 75,
    max_retries: int = 4,
    desc: str = "Batch-downloading GDC RNA",
) -> dict[str, tuple[bool, str]]:
    """Download GDC STAR-Counts TSVs in compressed .tar.gz batches via POST /data
    (reduces 609 HTTP requests -> ~9 requests, eliminating GDC connection resets!)."""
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
        batch_ok = False
        last_err = ""

        for attempt in range(max_retries):
            tmp_tar = Path(tempfile.gettempdir()) / f"gdc_rna_batch_{c_idx}_{attempt}.tar.gz"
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
                batch_ok = True
                break
            except Exception as exc:
                last_err = str(exc)
                time.sleep(2.5 * (2**attempt))
            finally:
                if tmp_tar.exists():
                    tmp_tar.unlink(missing_ok=True)

        # Fallback to individual retry for any file not extracted in this batch
        for fid, dest in chunk:
            if fid not in results or not results[fid][0]:
                _, ok, msg = download_single_rna(fid, dest, max_retries=3)
                results[fid] = (ok, msg if ok else f"batch_err={last_err}; single_err={msg}")

        if batch_ok:
            time.sleep(0.5)

    return results


def parse_star_counts_tpm(tsv_path: Path) -> dict[str, float]:
    """Parse a GDC STAR-Counts augmented TSV into {gene_symbol: log2(tpm_unstranded + 1)}
    restricted to protein-coding genes.
    """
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
            if len(parts) <= idx_tpm:
                continue
            if parts[0].startswith("N_"):
                continue
            if parts[idx_type] != "protein_coding":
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


def run_ulm_vectorized(X_z: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Exact vectorized Univariate Linear Model (ULM) TF activity t-statistics.

    Args:
      X_z: (N_samples, G_genes) reference-anchored z-scored gene expression.
      W:   (G_genes, K_tfs) signed regulon interaction matrix in {-1, 0, +1}.

    Returns:
      T:   (N_samples, K_tfs) regression slope t-statistics (identical to decoupleR ULM).
    """
    G = X_z.shape[1]
    # Center both X_z (per sample across genes) and W (per TF across genes)
    Xc = X_z - X_z.mean(axis=1, keepdims=True)
    Wc = W - W.mean(axis=0, keepdims=True)

    x_norm = np.linalg.norm(Xc, axis=1, keepdims=True)
    w_norm = np.linalg.norm(Wc, axis=0, keepdims=True)
    denom = np.maximum(x_norm @ w_norm, 1e-12)

    r = (Xc @ Wc) / denom
    r = np.clip(r, -0.999999, 0.999999)
    t_stats = r * np.sqrt((G - 2.0) / (1.0 - r * r))
    return t_stats


def effective_rank(M: np.ndarray) -> float:
    """Roy & Vetterli (2007) effective rank via Shannon entropy of singular values."""
    Mc = M - M.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Mc, compute_uv=False)
    s = s[s > 1e-10]
    p = s / s.sum()
    return float(np.exp(-np.sum(p * np.log(p))))


def main() -> None:
    parser = argparse.ArgumentParser(description="Download CollecTRI + RNA-seq and compute ULM TF regulon scores.")
    parser.add_argument("--cohort-csv", default="data/manifests/tcga_crc_paired_cohort.csv")
    parser.add_argument("--splits-csv", default="data/splits/tcga_crc_tss_stratified_5fold.csv")
    parser.add_argument("--tag", default="tcga_crc")
    parser.add_argument("--max-samples", type=int, default=30, help="0 = download all patients in cohort.")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--min-targets", type=int, default=15)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--val-fold", type=int, default=0, help="Holdout fold excluded from z-score anchor.")
    parser.add_argument(
        "--all-folds",
        action="store_true",
        help="Compute leak-free reference-anchored regulon scores for every fold present in splits-csv.",
    )
    args = parser.parse_args()

    # 1. Prior network
    collectri_path = download_collectri(Path("data/prior/collectri_human.tsv"))
    net = load_collectri_edges(collectri_path)
    print(f"[Prior] Loaded {len(net)} TFs and {sum(len(v) for v in net.values())} signed interactions.")

    # 2. Load cohort + fold assignments
    with Path(args.cohort_csv).open("r", encoding="utf-8") as f:
        cohort = list(csv.DictReader(f))
    fold_map: dict[str, int] = {}
    with Path(args.splits_csv).open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            fold_map[r["patient_id"]] = int(r["fold"])

    if args.max_samples > 0 and args.max_samples < len(cohort):
        # Sample balanced across folds so train & val folds are both represented in quick tests
        by_f: dict[int, list[dict[str, str]]] = defaultdict(list)
        for r in cohort:
            by_f[fold_map[r["patient_id"]]].append(r)
        picked: list[dict[str, str]] = []
        per_f = max(1, math.ceil(args.max_samples / len(by_f)))
        for fid in sorted(by_f):
            picked.extend(by_f[fid][:per_f])
        cohort = picked[: args.max_samples]
        print(f"[RNA] Running subset mode: {len(cohort)} patients balanced across folds.")

    # 3. Batch-download STAR-Counts TSVs from GDC (POST /data tar.gz archives)
    rna_dir = Path("data/raw/rna_star")
    tasks = [(r["rna_file_id"], rna_dir / f"{r['patient_id']}_{r['rna_file_id']}.tsv") for r in cohort]
    dl_status = download_gdc_rna_batch(tasks, batch_size=75, max_retries=4, desc="Batch-downloading TCGA RNA")
    ok_rows: list[tuple[dict[str, str], Path]] = []
    for (fid, path), row in zip(tasks, cohort):
        ok, msg = dl_status.get(fid, (False, "missing"))
        if ok:
            ok_rows.append((row, path))
        else:
            print(f"[WARN] Failed {row['patient_id']} ({fid}): {msg}")

    # Sort deterministically by patient_id
    ok_rows.sort(key=lambda x: x[0]["patient_id"])
    assert len(ok_rows) >= 5, "Too few RNA samples downloaded to score regulons."

    # 4. Parse expression matrix (protein-coding genes)
    print(f"[RNA] Parsing {len(ok_rows)} STAR-Counts files ...")
    sample_dicts = [parse_star_counts_tpm(p) for _, p in tqdm(ok_rows, desc="Parsing TPM")]
    common_genes = sorted(set.intersection(*(set(d.keys()) for d in sample_dicts)))

    X_raw = np.zeros((len(ok_rows), len(common_genes)), dtype=np.float32)
    patient_ids: list[str] = []
    folds: list[int] = []
    for i, ((row, _), d) in enumerate(zip(ok_rows, sample_dicts)):
        patient_ids.append(row["patient_id"])
        folds.append(fold_map[row["patient_id"]])
        X_raw[i, :] = [d[g] for g in common_genes]

    folds_arr = np.array(folds, dtype=np.int32)
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Cache parsed log2(TPM+1) expression matrix so baselines (DoRothEA/Hallmarks/NMF) don't re-parse TSVs
    expr_cache = out_dir / f"{args.tag}_expr_log2tpm.npz"
    np.savez_compressed(
        expr_cache,
        patient_ids=np.array(patient_ids),
        folds=folds_arr,
        gene_names=np.array(common_genes),
        X_log2tpm=X_raw,
    )
    print(f"[RNA] Cached expression matrix ({X_raw.shape[0]} x {X_raw.shape[1]}) -> {expr_cache}")

    target_folds = sorted(set(folds)) if args.all_folds else [args.val_fold]
    crc_panel = ["MYC", "STAT1", "IRF1", "E2F1", "HIF1A", "CDX2", "HNF4A", "SMAD3", "TP53", "NFKB1", "JUN", "SP1"]

    for vf in target_folds:
        train_mask = folds_arr != vf
        mu_train = X_raw[train_mask].mean(axis=0)
        sd_train = X_raw[train_mask].std(axis=0)
        keep_gene_mask = sd_train > 1e-6

        X = X_raw[:, keep_gene_mask]
        mu_f = mu_train[keep_gene_mask]
        sd_f = sd_train[keep_gene_mask]
        active_genes = [g for g, keep in zip(common_genes, keep_gene_mask) if keep]
        gene_to_idx = {g: i for i, g in enumerate(active_genes)}

        # Reference-anchored z-scoring (strictly using training fold stats!)
        X_z = (X - mu_f[None, :]) / sd_f[None, :]

        # Build CollecTRI weight matrix W (G x K_all) for TFs with >= min_targets
        eligible_tfs: list[str] = []
        w_cols: list[np.ndarray] = []
        for tf in sorted(net.keys()):
            hits = [(gene_to_idx[g], mor) for g, mor in net[tf].items() if g in gene_to_idx]
            if len(hits) >= args.min_targets:
                col = np.zeros(len(active_genes), dtype=np.float32)
                for idx, mor in hits:
                    col[idx] = mor
                eligible_tfs.append(tf)
                w_cols.append(col)

        W_all = np.stack(w_cols, axis=1)
        T_all = run_ulm_vectorized(X_z, W_all)

        # Select top-K most variable, non-redundant TFs strictly on training fold (no val leakage!)
        T_train = T_all[train_mask]
        tf_std_train = T_train.std(axis=0)
        ranked_idx = np.argsort(tf_std_train)[::-1]
        T_train_z = (T_train - T_train.mean(axis=0, keepdims=True)) / np.maximum(tf_std_train[None, :], 1e-8)

        selected_idx: list[int] = []
        for idx in ranked_idx:
            if len(selected_idx) >= args.top_k:
                break
            if selected_idx:
                corrs = np.abs((T_train_z[:, idx] @ T_train_z[:, selected_idx]) / T_train_z.shape[0])
                if float(corrs.max()) > 0.85:
                    continue
            selected_idx.append(int(idx))

        top_idx = np.array(selected_idx, dtype=int)
        top_tfs = [eligible_tfs[i] for i in top_idx]
        T_top = T_all[:, top_idx]

        eff_rank_all = effective_rank(T_all)
        eff_rank_top = effective_rank(T_top)

        reg_csv = out_dir / f"{args.tag}_regulons_top{len(top_tfs)}_fold{vf}.csv"
        with reg_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["patient_id", "fold"] + top_tfs)
            for pid, fld, row_vals in zip(patient_ids, folds, T_top):
                w.writerow([pid, fld] + [f"{v:.4f}" for v in row_vals])

        npz_path = out_dir / f"{args.tag}_stage1_fold{vf}.npz"
        np.savez_compressed(
            npz_path,
            patient_ids=np.array(patient_ids),
            folds=folds_arr,
            val_fold=np.int32(vf),
            tf_names=np.array(top_tfs),
            regulon_scores=T_top.astype(np.float32),
            all_tf_names=np.array(eligible_tfs),
            all_regulon_scores=T_all.astype(np.float32),
            active_genes=np.array(active_genes),
            train_gene_mu=mu_f.astype(np.float32),
            train_gene_sd=sd_f.astype(np.float32),
        )

        crc_markers = [t for t in crc_panel if t in eligible_tfs]
        print(
            f"[Fold {vf}] n_train={int(train_mask.sum())}, n_val={int((~train_mask).sum())} | "
            f"genes={X_z.shape[1]} -> eligible={len(eligible_tfs)} -> top-{len(top_tfs)} | "
            f"eff_rank={eff_rank_top:.1f}/{eff_rank_all:.1f} | CRC={len(crc_markers)}/12"
        )
        if vf == target_folds[0]:
            print(f"         Top 15 TFs (Fold {vf}): {', '.join(top_tfs[:15])}")

    print(f"\n=== Stage 1 Complete ({len(target_folds)} fold(s) saved in {out_dir}) ===")


if __name__ == "__main__":
    main()
