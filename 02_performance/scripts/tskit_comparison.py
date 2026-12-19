#!/usr/bin/env python
"""
tskit's own statistics against a genotype matrix plus pg_gpu.

Answers whether, starting from a tree sequence, it is faster to use
tskit's site statistics or to convert the tree sequence to a genotype
matrix (HaplotypeMatrix.from_ts) and use pg_gpu. For each sample size it
simulates a two-population tree sequence, then times on the same host:

  - tskit, each statistic on the tree sequence in memory (mode="site");
  - pg_gpu, the conversion (from_ts plus the transfer to the GPU) once,
    then each statistic, after one untimed warm-up call.

Both tools compute the same quantities, as raw sums where tskit is asked
for span_normalise=False, and the relative difference of every value is
recorded (for Tajima's D, against a float64 evaluation of tskit's own
formula, because tskit's value overflows for large samples; for the
one-population SFS, over the classes where the
population segregates; tskit also counts sites fixed in it; for r^2,
over pairs of different sites). Each time is
the median of N_REPS calls.

Produces:
  - tables/tskit_comparison.csv   one row per sample size and statistic
"""

import argparse
import os
import time

import msprime
import numpy as np
import pandas as pd

OUT_DIR_TBL = "02_performance/tables"
OUT_CSV = f"{OUT_DIR_TBL}/tskit_comparison.csv"
TS_DIR = "02_performance/data/tskit_comparison"

SEQ_LEN = 10_000_000
NE = 10_000
MU = 1.25e-8
REC = 1e-8
SPLIT_TIME = 10_000
WINDOW = 100_000
N_REPS = 3
LD_SITES = 2_000  # two-allele sites in the r^2 block
SAMPLE_SIZES = [1_000, 10_000, 100_000]  # haplotypes, split evenly
SEED = 42


def simulate(n_hap):
    """Two populations of n_hap / 2 haplotypes that split SPLIT_TIME ago."""
    path = f"{TS_DIR}/two_pop_{n_hap}.trees"
    if os.path.exists(path):
        import tskit
        return tskit.load(path)
    dem = msprime.Demography()
    dem.add_population(name="A", initial_size=NE)
    dem.add_population(name="B", initial_size=NE)
    dem.add_population(name="anc", initial_size=NE)
    dem.add_population_split(time=SPLIT_TIME, derived=["A", "B"], ancestral="anc")
    ts = msprime.sim_ancestry(
        samples={"A": n_hap // 4, "B": n_hap // 4}, demography=dem,
        sequence_length=SEQ_LEN, recombination_rate=REC, random_seed=SEED)
    ts = msprime.sim_mutations(ts, rate=MU, random_seed=SEED)
    os.makedirs(TS_DIR, exist_ok=True)
    ts.dump(path)
    return ts


def tajimas_d_float64(pi, S, n):
    """Tajima's D from pi, segregating sites and n, all in float64.

    The formula of tskit's TreeSequence.Tajimas_D. tskit evaluates it with
    the sample size as uint32, so 9 n (n - 1) wraps for n above 21,845 and
    its D is wrong there; this is the reference pg_gpu is compared with.
    """
    n = float(n)
    k = np.arange(1, int(n))
    h, g = np.sum(1.0 / k), np.sum(1.0 / k**2)
    a = (n + 1) / (3 * (n - 1) * h) - 1 / h**2
    b = 2 * (n**2 + n + 3) / (9 * n * (n - 1)) - (n + 2) / (h * n) + g / h**2
    return (pi - S / h) / np.sqrt(a * S + (b / (h**2 + g)) * S * (S - 1))


def median_time(fn, sync=None, warmup=False):
    """Median wall time of N_REPS calls, and the last result."""
    if warmup:
        fn()
        if sync:
            sync()
    times = []
    for _ in range(N_REPS):
        if sync:
            sync()
        t0 = time.perf_counter()
        out = fn()
        if sync:
            sync()
        times.append(time.perf_counter() - t0)
    return float(np.median(times)), out


def to_np(x):
    import cupy as cp
    return cp.asnumpy(x) if isinstance(x, cp.ndarray) else np.asarray(x)


def column(df, *names):
    """The first of names that is a column of df, as a NumPy array."""
    for n in names:
        if n in df.columns:
            return df[n].to_numpy()
    raise KeyError(f"none of {names} in {list(df.columns)}")


def run_size(n_hap):
    import cupy as cp
    from pg_gpu import HaplotypeMatrix, admixture, diversity, divergence, sfs
    from pg_gpu import windowed_analysis

    ts = simulate(n_hap)
    A = ts.samples(population=0)
    B = ts.samples(population=1)
    windows = np.arange(0, SEQ_LEN + WINDOW, WINDOW)
    print(f"\n{n_hap:,} haplotypes: {ts.num_sites:,} sites, {ts.num_trees:,} trees",
          flush=True)
    sync = cp.cuda.Stream.null.synchronize

    def convert():
        hm = HaplotypeMatrix.from_ts(ts)
        hm.sample_sets = {"A": list(range(len(A))),
                          "B": list(range(len(A), len(A) + len(B)))}
        hm.transfer_to_gpu()
        return hm

    # Rows of from_ts follow ts.samples(), which lists A's samples first.
    assert np.array_equal(ts.samples(), np.concatenate([A, B]))
    # One timed conversion: it is CPU-bound, and two copies of the largest
    # matrix (from_ts keeps tskit's int32 genotypes) do not fit on the GPU.
    sync()
    t0 = time.perf_counter()
    hm = convert()
    sync()
    t_conv = time.perf_counter() - t0
    print(f"  from_ts + transfer: {t_conv:.3f}s", flush=True)

    # r^2 over the first LD_SITES sites with exactly two alleles; the two
    # tools need not define r^2 alike at sites with more.
    two_allele = np.flatnonzero(cp.asnumpy(cp.asarray(hm.haplotypes).max(axis=0)) == 1)
    ld_idx = two_allele[:LD_SITES]
    ld_idx_gpu = cp.asarray(ld_idx)

    stats = [
        ("pi", lambda: ts.diversity([A], mode="site", span_normalise=False),
               lambda: diversity.pi(hm, population="A", span_normalize=False)),
        ("segregating sites",
               lambda: ts.segregating_sites([A], mode="site", span_normalise=False),
               lambda: diversity.segregating_sites(hm, population="A")),
        ("tajimas_d", lambda: ts.Tajimas_D([A], mode="site"),
               lambda: diversity.tajimas_d(hm, population="A")),
        ("dxy", lambda: ts.divergence([A, B], mode="site", span_normalise=False),
               lambda: divergence.dxy(hm, "A", "B", span_normalize=False)),
        ("fst (tskit form)", lambda: ts.Fst([A, B], mode="site"),
               lambda: divergence.fst_tskit(hm, "A", "B")),
        ("f2", lambda: ts.f2([A, B], mode="site", span_normalise=False),
               lambda: np.nansum(to_np(admixture.patterson_f2(hm, "A", "B")))),
        ("sfs", lambda: ts.allele_frequency_spectrum([A], polarised=True,
                                                     span_normalise=False),
               lambda: sfs.sfs(hm, population="A")),
        ("joint sfs", lambda: ts.allele_frequency_spectrum([A, B], polarised=True,
                                                           span_normalise=False),
               lambda: sfs.joint_sfs(hm, pop1="A", pop2="B")),
        ("windowed pi (100 kb)",
               lambda: ts.diversity([A], windows=windows, mode="site",
                                    span_normalise=False),
               lambda: column(windowed_analysis(hm, window_size=WINDOW,
                   statistics=["pi"], populations=["A"], span_normalize=False),
                   "pi_A", "pi")),
        (f"r2 matrix ({len(ld_idx):,} sites)",
               lambda: ts.ld_matrix(sites=[ld_idx.tolist()], stat="r2", mode="site"),
               lambda: hm.get_subset(ld_idx_gpu).pairwise_r2()),
        ("windowed dxy (100 kb)",
               lambda: ts.divergence([A, B], windows=windows, mode="site",
                                     span_normalise=False),
               lambda: column(windowed_analysis(hm, window_size=WINDOW,
                   statistics=["dxy"], populations=["A", "B"], span_normalize=False),
                   "dxy_A_B", "dxy")),
    ]

    rows = []
    for name, ts_fn, pg_fn in stats:
        t_ts, v_ts = median_time(ts_fn)
        t_pg, v_pg = median_time(pg_fn, sync=sync, warmup=True)
        a = np.ravel(np.asarray(v_ts, dtype=float))
        b = np.ravel(to_np(v_pg).astype(float))
        note = ""
        if name == "tajimas_d":
            ref = tajimas_d_float64(
                float(np.ravel(ts.diversity([A], mode="site", span_normalise=False))[0]),
                float(np.ravel(ts.segregating_sites([A], mode="site", span_normalise=False))[0]),
                len(A))
            if abs(a[0] - ref) > 1e-9 * abs(ref):
                note = (f"tskit's Tajimas_D is {a[0]:.6g}, not {ref:.6g}: it computes "
                        f"9 n (n - 1) in uint32, which wraps for n = {len(A):,}")
            a = np.array([ref])
        if name == "sfs":
            # Sites that vary only in B are fixed in A: tskit counts them in
            # A's end classes (0 and n), and pg_gpu leaves fixed classes
            # empty. Compare the classes where A segregates.
            a, b = a[1:-1], b[1:-1]
        if name.startswith("r2 matrix"):
            # The diagonal is a site with itself: tskit gives 1, pg_gpu 0.
            off = ~np.eye(len(ld_idx), dtype=bool).ravel()
            a, b = a[off], b[off]
        if a.shape != b.shape:
            rel = absd = np.nan
            print(f"  {name}: shapes differ, tskit {a.shape} pg_gpu {b.shape}")
        else:
            # Relative to |tskit|, floored at 1e-12 so that two values that
            # are both zero to rounding (e.g. r^2 of 5e-35 against 0) do not
            # count as different.
            ok = np.isfinite(a) & np.isfinite(b)
            diff = np.abs(a[ok] - b[ok])
            absd = float(diff.max()) if ok.any() else 0.0
            rel = float((diff / np.maximum(np.abs(a[ok]), 1e-12)).max()) if ok.any() else 0.0
        rows.append({"n_haplotypes": n_hap, "n_sites": ts.num_sites,
                     "n_trees": ts.num_trees, "statistic": name,
                     "tskit_s": t_ts, "pg_gpu_s": t_pg, "max_rel_diff": rel,
                     "max_abs_diff": absd, "note": note})
        print(f"  {name:22s} tskit {t_ts:8.4f}s  pg_gpu {t_pg:8.4f}s  "
              f"rel diff {rel:.1e}  {note}", flush=True)
    rows.append({"n_haplotypes": n_hap, "n_sites": ts.num_sites,
                 "n_trees": ts.num_trees, "statistic": "from_ts + transfer",
                 "tskit_s": np.nan, "pg_gpu_s": t_conv, "max_rel_diff": np.nan,
                 "max_abs_diff": np.nan, "note": ""})
    del hm
    cp.get_default_memory_pool().free_all_blocks()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--sizes", type=int, nargs="+", default=SAMPLE_SIZES,
                        help="haplotype counts to run (default: %(default)s)")
    args = parser.parse_args()

    rows = []
    for n in args.sizes:
        rows.extend(run_size(n))
    df = pd.DataFrame(rows)
    os.makedirs(OUT_DIR_TBL, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    print("\nTotals (all statistics once):")
    for n, sub in df.groupby("n_haplotypes"):
        stat = sub[sub.statistic != "from_ts + transfer"]
        conv = sub.loc[sub.statistic == "from_ts + transfer", "pg_gpu_s"].iloc[0]
        print(f"  {n:>7,} haplotypes: tskit {stat.tskit_s.sum():.2f}s, "
              f"pg_gpu {stat.pg_gpu_s.sum():.2f}s compute + {conv:.2f}s conversion")
    print(f"Saved {OUT_CSV}")


if __name__ == "__main__":
    main()
