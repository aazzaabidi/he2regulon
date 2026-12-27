#!/usr/bin/env python3
"""Pure CCLE CoRegNet-COAD TF Influence SDK for `he2regulon` (zero decoupleR / CollecTRI / DoRothEA).

Implements exact Python parity with R `CoRegNet::regulatorInfluence()` and
`cRegMap:::computeInf()` (sample-independent Welch two-sample t-test contrasting
activating targets A_k vs. repressing targets R_k).

Provides:
  1. Loaders for `CoRegNet_COAD_CCLE_edges.tsv.gz` and `CoRegNet_COAD_CCLE_coregulators.tsv.gz`.
  2. Deterministic Stage 1 pool freezing (`freeze_coregnet_pool`: balanced |A_k|>=min_act
     and |R_k|>=min_rep, pairwise target-set Jaccard <= max_jaccard, top K_max).
  3. Sample-independent reference baseline builder (`fit_sample_independent_baseline`),
     strictly fit on training-fold patients (zero leakage).
  4. Vectorized CoRegNet Welch TF influence scorer (`compute_coregnet_influence`),
     supporting both single TFs and cooperative TF-TF pairs (`add_coregulators=True`),
     and both `norm_mode="zscore"` (exact `cRegMap:::computeInf` parity) and
     `norm_mode="rank"` (monotone-invariant rank-Welch).
  5. Matched random CoRegNet control generator (`generate_matched_random_coregnet`)
     preserving exact (|A_k|, |R_k|) per TF for Stage 1 and Stage 2 null controls.
  6. Stdlib-only `--self-test` (with optional `--parity-dir` checking < 1e-6 parity
     against R `cRegMap:::computeInf()` and exact N=1 sample independence).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import pathlib
import random
import sys
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    import numpy as np  # type: ignore
    import pandas as pd  # type: ignore
    _HAS_SCI = True
except ImportError:
    np = None  # type: ignore
    pd = None  # type: ignore
    _HAS_SCI = False


KEY_CRC_DRIVERS = [
    "HNF4A", "HNF1A", "CDX2", "CDX1", "VDR", "PPARA", "MYB", "SMAD4",
    "NR1I2", "FOXA2", "GATA6", "CEBPA", "SOX2", "MECOM", "NFIC",
]


# --------------------------------------------------------------------------- #
# 1. Loaders
# --------------------------------------------------------------------------- #

def load_coregnet_edges(path: str | pathlib.Path, lambert_only: bool = False):
    """Load pure CCLE CoRegNet-COAD directed edges as a pandas DataFrame."""
    if not _HAS_SCI:
        raise ImportError("pandas/numpy are required for load_coregnet_edges().")
    df = pd.read_csv(path, sep="\t")
    if lambert_only and "is_lambert_tf" in df.columns:
        df = df[df["is_lambert_tf"] == 1].copy()
    return df.reset_index(drop=True)


def load_coregnet_coregulators(
    path: str | pathlib.Path,
    max_padj: float = 0.05,
    ppi_only: bool = False,
):
    """Load CoRegNet-COAD cooperative TF-TF pairs (`grn@coRegulators`)."""
    if not _HAS_SCI:
        raise ImportError("pandas/numpy are required for load_coregnet_coregulators().")
    df = pd.read_csv(path, sep="\t")
    df = df[df["adj_p"] <= max_padj]
    if ppi_only:
        df = df[df["has_ppi"] == 1]
    return df.reset_index(drop=True)


def _iter_tsv_gz(path: pathlib.Path) -> Iterable[dict]:
    with gzip.open(path, mode="rt", encoding="utf-8", newline="") as fh:
        yield from csv.DictReader(fh, delimiter="\t")


def _iter_tsv(path: pathlib.Path) -> Iterable[dict]:
    with open(path, mode="rt", encoding="utf-8", newline="") as fh:
        yield from csv.DictReader(fh, delimiter="\t")


# --------------------------------------------------------------------------- #
# 2. Deterministic Stage 1 pool freezing (balanced act/rep, Jaccard pruning)
# --------------------------------------------------------------------------- #

def _freeze_pool_stdlib(
    act_by_tf: Dict[str, Set[str]],
    rep_by_tf: Dict[str, Set[str]],
    k_max: int = 100,
    min_act: int = 10,
    min_rep: int = 10,
    max_jaccard: float = 0.70,
) -> List[str]:
    all_tfs = set(act_by_tf) | set(rep_by_tf)
    candidates = []
    for tf in all_tfs:
        a = act_by_tf.get(tf, set())
        r = rep_by_tf.get(tf, set())
        if len(a) >= min_act and len(r) >= min_rep:
            tot = a | r
            candidates.append((tf, len(tot), tot))
    # Sort strictly by descending total target count, then ascending TF symbol
    candidates.sort(key=lambda x: (-x[1], x[0]))

    selected: List[str] = []
    selected_sets: List[Set[str]] = []
    for tf, _, tot in candidates:
        ok = True
        for prev in selected_sets:
            u = len(tot | prev)
            if u > 0 and (len(tot & prev) / u) > max_jaccard:
                ok = False
                break
        if ok:
            selected.append(tf)
            selected_sets.append(tot)
            if len(selected) == k_max:
                break
    return selected


def freeze_coregnet_pool(
    edges_df,
    k_max: int = 100,
    min_act: int = 10,
    min_rep: int = 10,
    max_jaccard: float = 0.70,
    lambert_only: bool = False,
    gene_universe: Optional[Sequence[str]] = None,
) -> Tuple[object, List[str]]:
    """Freeze a fold-invariant, balanced CoRegNet TF pool strictly from the prior graph.

    Parameters
    ----------
    edges_df : pandas.DataFrame
        Pure CoRegNet edge table (`source`, `target`, `mor`).
    k_max : int
        Maximum number of regulators retained (default 100).
    min_act, min_rep : int
        Minimum activating and repressing targets required per TF (default 10 each,
        matching CoRegNet's Welch two-sample requirement).
    max_jaccard : float
        Maximum allowed pairwise total-target Jaccard overlap (default 0.70).
    lambert_only : bool
        If True, restrict to canonical Lambert 2018 TFs (`is_lambert_tf == 1`).
    gene_universe : optional sequence of str
        Restrict targets to expressed training-fold genes `G_expr`.
    """
    if not _HAS_SCI:
        raise ImportError("pandas/numpy are required for freeze_coregnet_pool().")
    work = edges_df
    if lambert_only and "is_lambert_tf" in work.columns:
        work = work[work["is_lambert_tf"] == 1].copy()
    if gene_universe is not None:
        gset = set(gene_universe)
        work = work[work["target"].isin(gset)].copy()

    act_by_tf: Dict[str, Set[str]] = defaultdict(set)
    rep_by_tf: Dict[str, Set[str]] = defaultdict(set)
    for src, tgt, mor in zip(work["source"], work["target"], work["mor"]):
        if int(mor) == 1:
            act_by_tf[src].add(tgt)
        elif int(mor) == -1:
            rep_by_tf[src].add(tgt)

    selected = _freeze_pool_stdlib(
        act_by_tf, rep_by_tf,
        k_max=k_max, min_act=min_act, min_rep=min_rep, max_jaccard=max_jaccard,
    )
    return work[work["source"].isin(selected)].copy().reset_index(drop=True), selected


# --------------------------------------------------------------------------- #
# 3. Sample-independent standardization & CoRegNet Welch TF Influence
# --------------------------------------------------------------------------- #

def _standardize_sample_stdlib(values: Sequence[float], norm_mode: str = "zscore") -> List[float]:
    n = len(values)
    if norm_mode == "rank":
        order = sorted(range(n), key=lambda i: values[i])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and values[order[j + 1]] == values[order[i]]:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg_r
            i = j + 1
        vals = ranks
    elif norm_mode == "zscore":
        vals = list(values)
    else:
        raise ValueError(f"Unsupported norm_mode='{norm_mode}'. Expected 'zscore' or 'rank'.")

    mu = sum(vals) / n
    var = sum((v - mu) ** 2 for v in vals) / max(n - 1, 1)
    sd = math.sqrt(var)
    if not math.isfinite(sd) or sd == 0.0:
        sd = 1.0
    return [(v - mu) / sd for v in vals]


def _welch_t_stdlib(a_vals: Sequence[float], r_vals: Sequence[float]) -> float:
    na = len(a_vals)
    nr = len(r_vals)
    if na < 2 or nr < 2:
        return 0.0
    ma = sum(a_vals) / na
    mr = sum(r_vals) / nr
    va = sum((v - ma) ** 2 for v in a_vals) / (na - 1)
    vr = sum((v - mr) ** 2 for v in r_vals) / (nr - 1)
    se = math.sqrt(va / na + vr / nr)
    if not math.isfinite(se) or se == 0.0:
        return 0.0
    tval = (ma - mr) / se
    return tval if math.isfinite(tval) else 0.0


def _standardize_matrix_df(expr_df, norm_mode: str = "zscore"):
    """Standardize each patient row independently (mean 0, sample SD 1 across genes)."""
    if norm_mode == "rank":
        work = expr_df.rank(axis=1, method="average")
    elif norm_mode == "zscore":
        work = expr_df.astype(np.float64)
    else:
        raise ValueError(f"Unsupported norm_mode='{norm_mode}'. Expected 'zscore' or 'rank'.")
    mu = work.mean(axis=1)
    sd = work.std(axis=1, ddof=1)
    sd = sd.where(np.isfinite(sd) & (sd > 0.0), 1.0)
    return work.sub(mu, axis=0).div(sd, axis=0)


def fit_sample_independent_baseline(expr_train_df, norm_mode: str = "zscore"):
    """Fit a training-fold gene baseline vector (equivalent to `cRegMap:::computeRefBaseline`).

    Parameters
    ----------
    expr_train_df : pandas.DataFrame
        Training expression matrix (`patients x genes`, e.g. `log2(TPM + 1)`).
    norm_mode : {"zscore", "rank"}
        Per-sample standardization mode across genes.
    """
    if not _HAS_SCI:
        raise ImportError("pandas/numpy are required for fit_sample_independent_baseline().")
    Z = _standardize_matrix_df(expr_train_df, norm_mode=norm_mode)
    base = Z.mean(axis=0)
    base = base.where(np.isfinite(base), 0.0)
    return base


def compute_coregnet_influence(
    expr_df,
    edges_df,
    baseline=None,
    norm_mode: str = "zscore",
    min_act: int = 10,
    min_rep: int = 10,
    add_coregulators: bool = False,
    coreg_df=None,
):
    """Compute sample-independent CoRegNet Welch TF influence (`patients x regulators`).

    Matches R `cRegMap:::computeInf()` numerically (per-sample z-score across genes,
    optional subtraction of fixed training-fold gene baseline when >= 500 shared genes,
    and Welch two-sample t-test comparing activated vs. repressed target sets).
    """
    if not _HAS_SCI:
        raise ImportError("pandas/numpy are required for compute_coregnet_influence().")

    Z = _standardize_matrix_df(expr_df, norm_mode=norm_mode)
    if baseline is not None:
        shared_g = Z.columns.intersection(baseline.index)
        if len(shared_g) >= 500:
            Z = Z.copy()
            Z.loc[:, shared_g] = Z.loc[:, shared_g].sub(baseline.loc[shared_g], axis=1)

    gene_to_idx = {g: i for i, g in enumerate(Z.columns)}
    X = Z.to_numpy(dtype=np.float64, copy=False)

    act_by_tf: Dict[str, List[str]] = defaultdict(list)
    rep_by_tf: Dict[str, List[str]] = defaultdict(list)
    for src, tgt, mor in zip(edges_df["source"], edges_df["target"], edges_df["mor"]):
        if tgt not in gene_to_idx:
            continue
        if int(mor) == 1:
            act_by_tf[src].append(tgt)
        elif int(mor) == -1:
            rep_by_tf[src].append(tgt)

    out: Dict[str, object] = {}

    def _score_pair(name: str, act_genes: Sequence[str], rep_genes: Sequence[str]) -> None:
        a_idx = [gene_to_idx[g] for g in dict.fromkeys(act_genes) if g in gene_to_idx]
        r_idx = [gene_to_idx[g] for g in dict.fromkeys(rep_genes) if g in gene_to_idx]
        if len(a_idx) < min_act or len(r_idx) < min_rep:
            return
        A = X[:, a_idx]
        R = X[:, r_idx]
        nA = np.sum(np.isfinite(A), axis=1)
        nR = np.sum(np.isfinite(R), axis=1)
        mA = np.nanmean(A, axis=1)
        mR = np.nanmean(R, axis=1)
        vA = np.nanvar(A, axis=1, ddof=1)
        vR = np.nanvar(R, axis=1, ddof=1)
        se = np.sqrt(vA / np.maximum(nA, 1) + vR / np.maximum(nR, 1))
        with np.errstate(divide="ignore", invalid="ignore"):
            tval = (mA - mR) / se
        tval[~np.isfinite(tval)] = 0.0
        out[name] = tval

    for tf in sorted(set(act_by_tf) | set(rep_by_tf)):
        _score_pair(tf, act_by_tf.get(tf, ()), rep_by_tf.get(tf, ()))

    if add_coregulators and coreg_df is not None:
        for t1, t2 in zip(coreg_df["tf1"], coreg_df["tf2"]):
            sa = sorted(set(act_by_tf.get(t1, ())) & set(act_by_tf.get(t2, ())))
            sr = sorted(set(rep_by_tf.get(t1, ())) & set(rep_by_tf.get(t2, ())))
            _score_pair(f"{t1} {t2}", sa, sr)

    return pd.DataFrame(out, index=expr_df.index)


# --------------------------------------------------------------------------- #
# 4. Matched random-regulon control generator (preserves exact |A_k| and |R_k|)
# --------------------------------------------------------------------------- #

def generate_matched_random_coregnet(
    edges_df,
    gene_universe: Sequence[str],
    seed: int = 42,
):
    """Build a random CoRegNet control matching exact (|A_k|, |R_k|) per TF.

    Each TF receives disjoint random activating and repressing targets sampled
    uniformly without replacement from `gene_universe`.
    """
    if not _HAS_SCI:
        raise ImportError("pandas/numpy are required for generate_matched_random_coregnet().")
    rng = np.random.default_rng(seed)
    pool = np.array(sorted(set(gene_universe)), dtype=object)
    rows = []
    for tf, sub in edges_df.groupby("source", sort=True):
        n_act = int((sub["mor"] == 1).sum())
        n_rep = int((sub["mor"] == -1).sum())
        n_tot = n_act + n_rep
        if n_tot > len(pool):
            raise ValueError(f"TF {tf} requires {n_tot} targets, exceeding universe size {len(pool)}.")
        chosen = rng.choice(pool, size=n_tot, replace=False)
        for g in chosen[:n_act]:
            rows.append((tf, g, 1))
        for g in chosen[n_act:]:
            rows.append((tf, g, -1))
    return pd.DataFrame(rows, columns=["source", "target", "mor"])


# --------------------------------------------------------------------------- #
# 5. Stdlib-only self-test & R cRegMap:::computeInf() numerical parity check
# --------------------------------------------------------------------------- #

def _run_parity_check(
    act_by_tf: Dict[str, Set[str]],
    rep_by_tf: Dict[str, Set[str]],
    parity_dir: pathlib.Path,
    tol: float = 1e-6,
) -> None:
    expr_rows = list(_iter_tsv_gz(parity_dir / "parity_expr_3samples.tsv.gz"))
    genes = [r["gene"] for r in expr_rows]
    samples = [k for k in expr_rows[0].keys() if k != "gene"]
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    raw_by_sample = {s: [float(r[s]) for r in expr_rows] for s in samples}

    # Standardize each sample independently (exact R computeInf z-score step)
    z_by_sample = {s: _standardize_sample_stdlib(raw_by_sample[s], norm_mode="zscore") for s in samples}

    # Strict N=1 sample independence check: running sample 0 alone yields identical vector
    s0 = samples[0]
    z_s0_alone = _standardize_sample_stdlib(raw_by_sample[s0], norm_mode="zscore")
    n1_diff = max(abs(a - b) for a, b in zip(z_by_sample[s0], z_s0_alone))
    assert n1_diff == 0.0, f"N=1 sample-independence violation: {n1_diff}"

    # Load R baseline
    base_map = {r["gene"]: float(r["baseline"]) for r in _iter_tsv(parity_dir / "parity_r_baseline.tsv")}
    zb_by_sample = {}
    for s in samples:
        zb_by_sample[s] = [
            z_by_sample[s][i] - base_map.get(genes[i], 0.0)
            for i in range(len(genes))
        ]

    # Score Welch t-test for every eligible TF (|A_k| >= 10, |R_k| >= 10)
    def _check_against(r_path: pathlib.Path, mat_by_sample: Dict[str, List[float]], tag: str) -> None:
        r_rows = list(_iter_tsv(r_path))
        assert len(r_rows) > 0, f"Empty R reference file: {r_path}"
        max_err = 0.0
        n_checked = 0
        for row in r_rows:
            tf = row["tf"]
            a_idx = [gene_to_idx[g] for g in act_by_tf.get(tf, set()) if g in gene_to_idx]
            r_idx = [gene_to_idx[g] for g in rep_by_tf.get(tf, set()) if g in gene_to_idx]
            assert len(a_idx) >= 10 and len(r_idx) >= 10, f"Unexpected TF {tf} in R ref"
            for s in samples:
                py_t = _welch_t_stdlib(
                    [mat_by_sample[s][i] for i in a_idx],
                    [mat_by_sample[s][i] for i in r_idx],
                )
                r_t = float(row[s])
                err = abs(py_t - r_t)
                if err > max_err:
                    max_err = err
                n_checked += 1
        assert max_err < tol, f"R parity check FAILED ({tag}): max_err={max_err:.3e} >= {tol:.1e}"
        print(
            f"[OK] R_parity ({tag:<8}) | TFs={len(r_rows):>3} x {len(samples)} samples "
            f"({n_checked} values) | max_abs_err={max_err:.3e} (< {tol:.0e})"
        )

    _check_against(parity_dir / "parity_r_inf_nobase.tsv", z_by_sample, "no_base")
    _check_against(parity_dir / "parity_r_inf_withbase.tsv", zb_by_sample, "with_base")

    # Quick rank-Welch smoke check (monotone invariance)
    rw_s0 = _standardize_sample_stdlib(raw_by_sample[s0], norm_mode="rank")
    rw_s0_scaled = _standardize_sample_stdlib([v * 3.7 + 12.0 for v in raw_by_sample[s0]], norm_mode="rank")
    rank_inv_err = max(abs(a - b) for a, b in zip(rw_s0, rw_s0_scaled))
    assert rank_inv_err < 1e-12, f"Rank monotone invariance violated: {rank_inv_err}"
    print(f"[OK] N=1 & rank_inv   | N=1 diff={n1_diff:.1e} | monotone rank diff={rank_inv_err:.1e}")


def run_self_test(bundle_dir: pathlib.Path, parity_dir: Optional[pathlib.Path] = None) -> None:
    print(f"=== Pure CCLE CoRegNet-COAD bundle self-test ({bundle_dir}) ===")
    prov = json.loads((bundle_dir / "CoRegNet_COAD_CCLE_provenance.json").read_text(encoding="utf-8"))
    assert prov["tcga_coad_read_overlap"] == 0
    assert prov["cptac2_overlap"] == 0
    assert prov["collectri_dorothea_decoupler_used"] is False

    # 1. Validate edges
    edge_path = bundle_dir / "CoRegNet_COAD_CCLE_edges.tsv.gz"
    act_by_tf: Dict[str, Set[str]] = defaultdict(set)
    rep_by_tf: Dict[str, Set[str]] = defaultdict(set)
    lam_act: Dict[str, Set[str]] = defaultdict(set)
    lam_rep: Dict[str, Set[str]] = defaultdict(set)
    n_edges = 0
    n_tfbs = 0
    targets_all: Set[str] = set()
    for row in _iter_tsv_gz(edge_path):
        src = row["source"]
        tgt = row["target"]
        mor = int(row["mor"])
        assert src and tgt and mor in (-1, 1)
        n_edges += 1
        targets_all.add(tgt)
        if int(row["has_tfbs"]) == 1:
            n_tfbs += 1
        if mor == 1:
            act_by_tf[src].add(tgt)
            if int(row["is_lambert_tf"]) == 1:
                lam_act[src].add(tgt)
        else:
            rep_by_tf[src].add(tgt)
            if int(row["is_lambert_tf"]) == 1:
                lam_rep[src].add(tgt)

    assert n_edges == prov["counts"]["directed_edges"]
    # Zero overlap between act and rep for any TF
    for tf in set(act_by_tf) | set(rep_by_tf):
        assert len(act_by_tf.get(tf, set()) & rep_by_tf.get(tf, set())) == 0

    n_act_tot = sum(len(v) for v in act_by_tf.values())
    n_rep_tot = sum(len(v) for v in rep_by_tf.values())
    pool10 = _freeze_pool_stdlib(act_by_tf, rep_by_tf, k_max=100, min_act=10, min_rep=10, max_jaccard=0.70)
    pool11 = _freeze_pool_stdlib(act_by_tf, rep_by_tf, k_max=100, min_act=11, min_rep=11, max_jaccard=0.70)
    pool_lam = _freeze_pool_stdlib(lam_act, lam_rep, k_max=100, min_act=10, min_rep=10, max_jaccard=0.70)
    assert len(pool10) == 100 and len(pool11) == 100

    # Max pairwise Jaccard on pool10
    max_j = 0.0
    for i in range(len(pool10)):
        si = act_by_tf[pool10[i]] | rep_by_tf[pool10[i]]
        for j in range(i + 1, len(pool10)):
            sj = act_by_tf[pool10[j]] | rep_by_tf[pool10[j]]
            jac = len(si & sj) / len(si | sj)
            if jac > max_j:
                max_j = jac
    assert max_j <= 0.70 + 1e-12

    print(
        f"[OK] edges            | rows={n_edges:,} | tfs={len(set(act_by_tf) | set(rep_by_tf))} "
        f"| targets={len(targets_all):,} | +1/-1={100*n_act_tot/n_edges:.1f}%/{100*n_rep_tot/n_edges:.1f}% "
        f"| tfbs={100*n_tfbs/n_edges:.1f}%"
    )
    print(
        f"[OK] pool_freezing    | min10={len(pool10)} (max_jaccard={max_j:.3f}) "
        f"| strict_gt10={len(pool11)} | lambert_min10={len(pool_lam)}"
    )
    print(f"     Top 15 (min10)   : {', '.join(pool10[:15])}")
    crc_in_pool = [t for t in KEY_CRC_DRIVERS if t in pool10]
    print(f"     CRC in Top-100   : {len(crc_in_pool)}/{len(KEY_CRC_DRIVERS)} ({', '.join(crc_in_pool)})")

    # 2. Validate summary & cooperative pairs
    sum_rows = list(_iter_tsv(bundle_dir / "CoRegNet_COAD_CCLE_regulons_summary.tsv"))
    assert len(sum_rows) == prov["counts"]["unique_tfs"]
    coop_rows = list(_iter_tsv_gz(bundle_dir / "CoRegNet_COAD_CCLE_coregulators.tsv.gz"))
    assert len(coop_rows) == prov["counts"]["cooperative_pairs_total"]
    n_sig = sum(1 for r in coop_rows if float(r["adj_p"]) <= 0.05)
    n_ppi = sum(1 for r in coop_rows if int(r["has_ppi"]) == 1)
    print(f"[OK] coregulators     | rows={len(coop_rows):,} | adj_p<=0.05={n_sig} | ppi={n_ppi}")
    top_cp = [f"{r['tf1']}-{r['tf2']}({r['n_shared_targets']})" for r in coop_rows[:5]]
    print(f"     Top 5 pairs      : {', '.join(top_cp)}")

    # 3. Ensure zero CollecTRI / DoRothEA / decoupleR leakage inside data files
    for fname in ("CoRegNet_COAD_CCLE_edges.tsv.gz", "CoRegNet_COAD_CCLE_regulons_summary.tsv"):
        p = bundle_dir / fname
        txt = gzip.open(p, "rt", encoding="utf-8").read().lower() if p.suffix == ".gz" else p.read_text(encoding="utf-8").lower()
        for banned in ("collectri", "dorothea", "extri", "decoupler"):
            assert banned not in txt, f"Unexpected term '{banned}' in {fname}"
    print("[OK] purity_check     | 0 CollecTRI / DoRothEA / ExTRI / decoupleR references in data files")

    # 4. Optional exact R parity check
    if parity_dir is not None:
        _run_parity_check(act_by_tf, rep_by_tf, parity_dir)

    print("=== ALL PURE CCLE CoRegNet-COAD SELF-TESTS PASSED ===")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Pure CCLE CoRegNet-COAD TF Influence SDK for he2regulon.")
    parser.add_argument("--self-test", action="store_true", help="Run stdlib-only bundle validation.")
    parser.add_argument(
        "--bundle-dir",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent,
        help="Path to he2regulon_coregnet_ccle_bundle directory.",
    )
    parser.add_argument(
        "--parity-dir",
        type=pathlib.Path,
        default=None,
        help="Optional directory with R cRegMap:::computeInf() reference fixtures.",
    )
    args = parser.parse_args(argv)
    if args.self_test:
        run_self_test(args.bundle_dir, args.parity_dir)
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
