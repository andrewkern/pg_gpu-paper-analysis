#!/usr/bin/env python
"""
Performance benchmark: pg_gpu vs scikit-allel on Ag1000G 3R (full arm).

Wraps the existing stress_test_ag1000g.py and reformats output as
publication-ready table and figure.

Produces:
  - tables/benchmark_3R.csv
  - figures/benchmark_speedups.pdf
  - figures/benchmark_walltimes.pdf

With --replot, rebuilds the two figures (and the deduplicated table) from
the committed tables/benchmark_3R.csv without timing anything.
"""

import argparse
import importlib.util
import os
import subprocess
import sys
import re
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import seaborn as sns

OUT_DIR_FIG = "02_performance/figures"
OUT_DIR_TBL = "02_performance/tables"
OUT_DIR_CACHE = "02_performance/cache"

# The stress test ships in the pg_gpu checkout that this interpreter
# imports, so the benchmark always times the pg_gpu version under test.
PG_GPU_ROOT = os.path.dirname(os.path.dirname(
    importlib.util.find_spec("pg_gpu").origin))
STRESS_TEST = os.path.join(PG_GPU_ROOT, "debug", "stress_test_ag1000g.py")
STRESS_CACHE = f"{OUT_DIR_CACHE}/stress_test_3R_results.txt"

# LD subset benchmark configuration
# Ag1000G Ag3.0 data root; AG1000G_ROOT points elsewhere on another host.
AG3 = os.environ.get("AG1000G_ROOT", "/sietch_colab/data_share/Ag1000G/Ag3.0")
ZARR_PATH = os.path.join(AG3, "vcf/phased_vcf/AgamP3.phased.zarr")
CHROM = "3R"
N_LD_SNPS = 10_000
N_DIP_PER_POP = 100  # mirrors stress_test_ag1000g.py
LD_CACHE = f"{OUT_DIR_CACHE}/ld_bench_3R.csv"


def bench_pairwise_ld():
    """Benchmark pg_gpu vs scikit-allel all-pairwise rogers_huff_r on
    the first N_LD_SNPS contiguous SNPs of CHROM, restricted to the
    first N_DIP_PER_POP diploids (mirrors the stress test's per-pop
    sizing). The full 3R x 2940-hap pairwise r matrix is intractable
    for scikit-allel, so this restricted setup gives a meaningful
    apples-to-apples timing point.

    Returns a row dict matching the parse_results schema.
    """
    import zarr
    import allel
    import cupy as cp
    from pg_gpu import GenotypeMatrix
    from pg_gpu.ld_statistics import rogers_huff_r

    print(f"Loading first {N_LD_SNPS:,} SNPs of {CHROM} for LD bench...",
          flush=True)
    t0 = time.time()
    store = zarr.open(ZARR_PATH, mode='r')
    chrom_grp = store[CHROM]
    positions = np.array(chrom_grp['variants/POS'][:N_LD_SNPS])
    gt = np.array(chrom_grp['calldata/GT'][:N_LD_SNPS, :N_DIP_PER_POP, :])
    n_var, n_dip, ploidy = gt.shape
    assert ploidy == 2

    haplotypes = np.empty((n_var, 2 * n_dip), dtype=gt.dtype)
    haplotypes[:, :n_dip] = gt[:, :, 0]
    haplotypes[:, n_dip:] = gt[:, :, 1]
    haplotypes = haplotypes.T  # (n_hap, n_var)
    print(f"  {haplotypes.shape[0]} haplotypes x {haplotypes.shape[1]:,} "
          f"variants ({time.time()-t0:.0f}s)", flush=True)

    # scikit-allel format: (n_var, n_dip) int8 dosages in {0,1,2}. Rogers-Huff
    # r is a diploid dosage statistic, so pg_gpu gets the same dosages.
    # haplotypes stacks allele 0 of every diploid, then allele 1.
    gn = (haplotypes[:n_dip] + haplotypes[n_dip:]).T.astype(np.int8)
    gm = GenotypeMatrix(gn.T, positions, int(positions[0]), int(positions[-1]))
    gm.transfer_to_gpu()

    print("Timing pg_gpu rogers_huff_r (1 warmup + 3 timed)...", flush=True)
    rogers_huff_r(gm); cp.cuda.Stream.null.synchronize()
    t_pg = []
    for _ in range(3):
        cp.cuda.Stream.null.synchronize()
        t = time.perf_counter()
        rogers_huff_r(gm)
        cp.cuda.Stream.null.synchronize()
        t_pg.append(time.perf_counter() - t)
    t_pg_med = float(np.median(t_pg))

    print("Timing scikit-allel rogers_huff_r (1 warmup + 3 timed)...",
          flush=True)
    allel.rogers_huff_r(gn)
    t_al = []
    for _ in range(3):
        t = time.perf_counter()
        allel.rogers_huff_r(gn)
        t_al.append(time.perf_counter() - t)
    t_al_med = float(np.median(t_al))

    speedup = t_al_med / t_pg_med if t_pg_med > 0 else float('nan')
    print(f"  pg_gpu={t_pg_med:.4f}s  allel={t_al_med:.4f}s  "
          f"speedup={speedup:.1f}x", flush=True)
    return {
        "statistic": f"ld.rogers_huff_r ({N_LD_SNPS//1000}k SNPs)",
        "pg_gpu_s": t_pg_med,
        "allel_s": t_al_med,
        "speedup": speedup,
    }


def parse_results(text):
    """Parse the stress test output into a DataFrame."""
    rows = []
    for line in text.split('\n'):
        # Match lines like: diversity.pi   0.142s   28.493s    201.2x
        m = re.match(r'^(\S+)\s+([\d.]+s|FAIL)\s+([\d.]+s|---)\s+([\d.]+x|---)\s*$', line.strip())
        if m:
            name = m.group(1)
            pg = float(m.group(2).rstrip('s')) if m.group(2) != 'FAIL' else np.nan
            al = float(m.group(3).rstrip('s')) if m.group(3) != '---' else np.nan
            sp = float(m.group(4).rstrip('x')) if m.group(4) != '---' else np.nan
            rows.append({"statistic": name, "pg_gpu_s": pg, "allel_s": al, "speedup": sp})
    return pd.DataFrame(rows)


# Okabe-Ito colours, one per tool, the same in every figure of the paper.
# pg_gpu, scikit-allel and PLINK2 differ in lightness as well as hue, so
# they stay apart under protanopia, deuteranopia and tritanopia and in a
# gray-scale print. moments is lighter than pg_gpu but near it in hue under
# protanopia, so a figure that shows both also names each bar.
# PLINK2 is Okabe-Ito black, softened to a dark gray.
TOOL_COLORS = {
    "pg_gpu": "#0072B2",        # blue
    "scikit-allel": "#D55E00",  # vermillion
    "PLINK2": "#333333",        # dark gray
    "moments": "#CC79A7",       # reddish purple
}
# Speedup tiers are ordered, so lightness carries them, not hue: a full
# 10x or more is solid pg_gpu blue, 1x to 10x is a pale tint of the same
# blue, and a slowdown is an open bar. Reference lines at the 1x and 10x
# ticks give each tier a position cue as well.
TIER_HIGH = TOOL_COLORS["pg_gpu"]
TIER_MID = "#9ECAE1"


def make_speedup_figure(df, outpath):
    """Horizontal bar chart of speedups."""
    compared = df.dropna(subset=['speedup']).sort_values('speedup')
    if len(compared) == 0:
        return

    sns.set_theme(style="ticks", context="paper", font_scale=1.3)
    fig, ax = plt.subplots(figsize=(7.2, 0.32 * len(compared) + 1.2))

    speedups = compared['speedup'].values
    fills = [TIER_HIGH if s >= 10 else TIER_MID if s >= 1 else "white"
             for s in speedups]
    # Each bar starts at 1x, so its length is the gain or the loss on the
    # log axis, and a slowdown would extend to the left of the 1x line.
    ax.barh(range(len(compared)), speedups - 1, left=1, height=0.7,
            color=fills, edgecolor=TIER_HIGH, linewidth=0.8)
    ax.set_yticks(range(len(compared)))
    ax.set_yticklabels(compared['statistic'].values)
    ax.set_xscale('log')
    ticks = [t for t in (0.1, 1, 10, 100, 1000)
             if speedups.min() / 2 <= t <= speedups.max() * 2]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}x" for t in ticks])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlim(min(0.8, speedups.min() / 1.3), speedups.max() * 1.6)
    ax.set_xlabel('Speedup (scikit-allel time / pg_gpu time)')
    ax.set_title('pg_gpu speedup on Ag1000G 3R', loc='left')
    ax.axvline(1, color='0.3', linewidth=0.8, zorder=0)
    ax.axvline(10, color='0.4', linestyle=':', linewidth=1, zorder=0)

    for sp, y in zip(speedups, range(len(compared))):
        ax.annotate(f"{sp:.0f}x" if sp >= 10 else f"{sp:.1f}x",
                    xy=(max(sp, 1), y), xytext=(4, 0),
                    textcoords='offset points', va='center', color='#1a1a1a')

    ax.set_ylim(-0.6, len(compared) - 0.4)
    sns.despine(ax=ax, offset=4)
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    fig.tight_layout()
    fig.savefig(outpath, bbox_inches='tight')
    print(f"Figure saved to {outpath}")


def make_walltime_figure(df, outpath):
    """Grouped bar chart of absolute wall-clock times."""
    compared = df.dropna(subset=['speedup']).sort_values('speedup', ascending=False)
    if len(compared) == 0:
        return

    sns.set_theme(style="ticks", context="paper", font_scale=1.3)
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    x = np.arange(len(compared))
    w = 0.4

    ax.bar(x - w/2, compared['pg_gpu_s'], w, label='pg_gpu',
           color=TOOL_COLORS['pg_gpu'], linewidth=0)
    ax.bar(x + w/2, compared['allel_s'], w, label='scikit-allel',
           color=TOOL_COLORS['scikit-allel'], linewidth=0)
    ax.set_yscale('log')
    ax.set_ylabel('Wall-clock time (s)')
    # Offsetting a spine resets its tick labels, so despine before the
    # labels are rotated.
    sns.despine(ax=ax, offset=4)
    ax.spines['bottom'].set_visible(False)
    ax.set_xticks(x)
    ax.set_xticklabels(compared['statistic'])
    plt.setp(ax.get_xticklabels(), rotation=55, ha='right',
             rotation_mode='anchor')
    ax.tick_params(axis='x', length=0)
    ax.set_xlim(-0.6, len(compared) - 0.4)
    ax.legend(frameon=False, loc='lower right', bbox_to_anchor=(1, 1),
              ncol=2, handlelength=1, borderaxespad=0)
    ax.set_title('Wall-clock time on Ag1000G 3R', loc='left')

    fig.tight_layout()
    fig.savefig(outpath, bbox_inches='tight')
    print(f"Figure saved to {outpath}")


def run_benchmarks():
    """Time pg_gpu against scikit-allel, or read the cached timings."""
    os.makedirs(OUT_DIR_CACHE, exist_ok=True)
    try:
        with open(STRESS_CACHE) as f:
            text = f.read()
        print(f"Using cached results from {STRESS_CACHE}")
    except FileNotFoundError:
        print(f"Running {STRESS_TEST} (about 30 min on full Ag1000G 3R)...")
        # The stress test names poppy's store in its own ZARR_PATH line; run
        # a copy that reads this script's ZARR_PATH, so AG1000G_ROOT holds.
        src = open(STRESS_TEST).read()
        line = next(ln for ln in src.splitlines() if ln.startswith("ZARR_PATH = "))
        stress_copy = os.path.join(OUT_DIR_CACHE, "stress_test_ag1000g.py")
        with open(stress_copy, "w") as f:
            f.write(src.replace(line, f"ZARR_PATH = {ZARR_PATH!r}", 1))
        result = subprocess.run(
            [sys.executable, os.path.abspath(stress_copy)],
            capture_output=True, text=True, cwd=PG_GPU_ROOT)
        text = result.stdout
        # The stress test exits 1 when any benchmark fails, and one is
        # expected to (randomized_pca runs out of GPU memory on the full
        # arm); the other results are still valid, so cache them anyway.
        if result.returncode != 0:
            print(f"Warning: stress test exited with code {result.returncode}")
            print(result.stderr[-500:] if result.stderr else "")
        if text.strip():
            with open(STRESS_CACHE, 'w') as f:
                f.write(text)
            print(f"Stress test output cached at {STRESS_CACHE}")

    df = parse_results(text)

    # LD subset benchmark (cached separately; pre-existing stress test
    # doesn't include all-pairwise LD because the full 3R x 2940-hap
    # matrix is intractable for scikit-allel).
    if os.path.exists(LD_CACHE):
        ld_df = pd.read_csv(LD_CACHE)
        print(f"\nUsing cached LD bench from {LD_CACHE}")
    else:
        print("\nRunning LD subset bench (not in stress test cache)...")
        ld_row = bench_pairwise_ld()
        ld_df = pd.DataFrame([ld_row])
        ld_df.to_csv(LD_CACHE, index=False)
        print(f"LD bench cached at {LD_CACHE}")
    return pd.concat([df, ld_df], ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--replot", action="store_true",
                        help="rebuild the figures from tables/benchmark_3R.csv "
                             "without timing anything")
    args = parser.parse_args()

    table = f"{OUT_DIR_TBL}/benchmark_3R.csv"
    df = pd.read_csv(table) if args.replot else run_benchmarks()
    # The stress test times sfs.sfs twice with the same call; keep one row
    # per statistic so it is neither drawn nor counted twice.
    df = df.drop_duplicates("statistic", keep="first").reset_index(drop=True)

    df.to_csv(table, index=False)
    print(f"\n{len(df)} statistics benchmarked")
    print(df.to_string(index=False))

    compared = df.dropna(subset=['speedup'])
    if len(compared) > 0:
        print(f"\nMedian speedup: {compared['speedup'].median():.1f}x")
        print(f"Range: {compared['speedup'].min():.1f}x - {compared['speedup'].max():.1f}x")

    make_speedup_figure(df, f"{OUT_DIR_FIG}/benchmark_speedups.pdf")
    make_walltime_figure(df, f"{OUT_DIR_FIG}/benchmark_walltimes.pdf")


if __name__ == "__main__":
    main()
