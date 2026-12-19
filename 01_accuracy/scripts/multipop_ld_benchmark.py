#!/usr/bin/env python
"""
Benchmark: pg_gpu multi-population LD statistics vs moments.

Recovered from ``pg_gpu/examples/multipop_ld_benchmark.py`` (last
present in pg_gpu at the parent of commit d0a2cf8, before PR #61's
examples cleanup). Produces the paper's per-population LD parity
figures.

Validates that pg_gpu produces the same LD statistics (DD, Dz, pi2)
as moments for an N-population model, and compares wall-clock time.

Produces:
  - 01_accuracy/figures/moments_ld_{n_pops}pop.png

Needs the ``moments`` pixi feature (msprime + moments.LD).

Usage:
    pixi run -e moments --manifest-path /home/adkern/pg_gpu/pixi.toml \\
        python 01_accuracy/scripts/multipop_ld_benchmark.py 2
    (and the same for 3 and 4)
"""

import io
import sys
import time
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

import msprime
import moments.LD.Parsing as mParsing
from pg_gpu.moments_ld import compute_ld_statistics

# Cache: VCFs + moments pickles persist across reruns so re-render of
# the plot doesn't pay the simulation + moments parsing cost twice.
CACHE_DIR = Path("01_accuracy/tables/multipop_ld_benchmark_cache")
OUT_DIR_FIG = Path("01_accuracy/figures")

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
# LD statistic types: Okabe-Ito colours that no tool uses, far apart in
# lightness (black, sky blue, orange), each with its own marker shape, so
# the type reads without colour too.
LD_TYPE_STYLE = {
    "DD": {"color": "#000000", "marker": "o"},
    "Dz": {"color": "#56B4E9", "marker": "s"},
    "pi2": {"color": "#E69F00", "marker": "^"},
}

BP_BINS = np.logspace(2, 6, 6)

# Simulation parameters
N_SAMPLES = 10
SEQ_LEN = 500_000
REC_RATE = 1e-8
MUT_RATE = 1e-7
SEED = 42


def _write_single_alt_vcf(ts, path, **kwargs):
    """Write ts as a VCF that keeps only sites with one ALT allele.

    moments skips every site with more than one ALT allele, while pg_gpu
    keeps a site whose present alleles are any two (for example REF and
    the second ALT). Keeping only one-ALT sites gives both libraries the
    same site set, so the comparison measures the computation alone.
    """
    buf = io.StringIO()
    ts.write_vcf(buf, **kwargs)
    with open(path, "w") as f:
        for line in buf.getvalue().splitlines(keepends=True):
            if line.startswith("#") or "," not in line.split("\t", 5)[4]:
                f.write(line)


def simulate_data(n_pops):
    """Simulate an N-population tree and write VCF + pop file."""
    CACHE_DIR.mkdir(exist_ok=True)
    vcf_path = CACHE_DIR / f"{n_pops}pop_benchmark.vcf"
    pop_path = CACHE_DIR / f"{n_pops}pop_benchmark_pops.txt"
    pops = [f"pop{i}" for i in range(n_pops)]

    if vcf_path.exists() and pop_path.exists():
        print("  Simulation: loaded from cache")
        return str(vcf_path), str(pop_path), pops

    demography = msprime.Demography()
    for i in range(n_pops):
        demography.add_population(name=f"pop{i}", initial_size=1000)

    # Chain of splits
    prev = "pop0"
    for i in range(1, n_pops):
        anc = f"anc_{'_'.join(str(j) for j in range(i + 1))}"
        demography.add_population(name=anc, initial_size=2000)
        demography.add_population_split(
            time=500 * i, derived=[prev, f"pop{i}"], ancestral=anc)
        prev = anc

    samples = {p: N_SAMPLES for p in pops}
    ts = msprime.sim_ancestry(
        samples=samples, demography=demography,
        sequence_length=SEQ_LEN, recombination_rate=REC_RATE,
        random_seed=SEED)
    ts = msprime.sim_mutations(ts, rate=MUT_RATE, random_seed=SEED)

    _write_single_alt_vcf(ts, vcf_path, allow_position_zero=True)

    with open(pop_path, 'w') as f:
        f.write("sample\tpop\n")
        for ind in ts.individuals():
            pop_name = ts.population(ind.population).metadata.get(
                'name', f"pop{ind.population}")
            f.write(f"tsk_{ind.id}\t{pop_name}\n")

    n_vars = ts.num_sites
    print(f"  Simulated {n_vars:,} variants, {N_SAMPLES} samples x {n_pops} pops")
    return str(vcf_path), str(pop_path), pops


def run_moments(vcf_path, pop_path, pops, n_pops, use_cache=True):
    """Run moments LD computation (with disk cache)."""
    cache_file = CACHE_DIR / f"moments_ld_{n_pops}pop.pkl"

    if use_cache and cache_file.exists():
        with open(cache_file, 'rb') as f:
            result = pickle.load(f)
        print("  moments: loaded from cache")
        return result['stats'], result['time']

    t0 = time.time()
    ld_stats = mParsing.compute_ld_statistics(
        vcf_path, pop_file=pop_path, pops=pops,
        bp_bins=BP_BINS, use_genotypes=False, report=False)
    elapsed = time.time() - t0

    with open(cache_file, 'wb') as f:
        pickle.dump({'stats': ld_stats, 'time': elapsed}, f)

    print(f"  moments: computed in {elapsed:.1f}s (cached for next run)")
    return ld_stats, elapsed


def run_pg_gpu(vcf_path, pop_path, pops):
    """Run pg_gpu LD computation from the VCF, timed as moments is.

    Both tools read the same VCF, population file and bins, and each time
    covers reading the VCF and computing the statistics. One untimed call
    first excludes the one-time CUDA start-up and kernel compilation.
    """
    def run():
        return compute_ld_statistics(
            str(vcf_path), pop_file=str(pop_path), pops=pops,
            bp_bins=BP_BINS, use_genotypes=False, report=False)

    run()
    t0 = time.time()
    gpu_stats = run()
    elapsed = time.time() - t0

    print(f"  pg_gpu: computed in {elapsed:.3f}s")
    return gpu_stats, elapsed


def compare(moments_stats, gpu_stats):
    """Compare moments and pg_gpu results."""
    stat_names = moments_stats['stats'][0]

    all_moments = []
    all_gpu = []
    all_labels = []

    for bin_idx in range(len(moments_stats['bins'])):
        mom_sums = moments_stats['sums'][bin_idx]
        gpu_sums = gpu_stats['sums'][bin_idx]

        for s, mv, gv in zip(stat_names, mom_sums, gpu_sums):
            all_moments.append(mv)
            all_gpu.append(gv)
            all_labels.append(s)

    mom = np.array(all_moments)
    gpu = np.array(all_gpu)
    rel_err = np.abs(gpu - mom) / (np.abs(mom) + 1e-10)

    print(f"\n  {len(mom)} statistic-bin pairs compared")
    print(f"  Correlation: {np.corrcoef(mom, gpu)[0,1]:.8f}")
    print(f"  Mean relative error: {rel_err.mean():.2e}")
    print(f"  Max relative error:  {rel_err.max():.2e}")
    print(f"  Pairs with <1% error: {(rel_err < 0.01).sum()}/{len(rel_err)}")

    return mom, gpu, all_labels, stat_names


def plot_results(mom, gpu, labels, stat_names, t_moments, t_pg, n_pops):
    """Create a two-panel figure: correspondence plot + timing comparison."""
    sns.set_theme(style="ticks", context="talk")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5),
                              gridspec_kw={'width_ratios': [3, 2]})

    ax = axes[0]
    types = np.array(['DD' if lab.startswith('DD') else
                      'Dz' if lab.startswith('Dz') else 'pi2'
                      for lab in labels])
    for ld_type, style in LD_TYPE_STYLE.items():
        sel = types == ld_type
        ax.scatter(mom[sel], gpu[sel], label=ld_type, alpha=0.8, s=40,
                   linewidths=0, **style)
    lo = min(mom.min(), gpu.min())
    hi = max(mom.max(), gpu.max())
    margin = (hi - lo) * 0.05
    ax.plot([lo - margin, hi + margin], [lo - margin, hi + margin],
            color='0.5', linestyle='--', linewidth=0.8, zorder=0)
    ax.set_xlabel("moments")
    ax.set_ylabel("pg_gpu")
    ax.set_title(f"{n_pops}-population LD statistics", loc='left')
    ax.set_xscale('symlog', linthresh=1e-6)
    ax.set_yscale('symlog', linthresh=1e-6)
    ticks = [-1e-2, -1e-4, 0, 1e-4, 1e-2, 1, 1e2]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.legend(loc='upper left', frameon=False, handletextpad=0.2)
    sns.despine(ax=ax)

    ax2 = axes[1]
    tools = ['moments', 'pg_gpu']
    times = [t_moments, t_pg]
    ax2.bar(tools, times, color=[TOOL_COLORS[t] for t in tools], linewidth=0)
    ax2.set_ylabel("Wall time (s)")
    ax2.set_title(f"Speedup: {t_moments/t_pg:.0f}x", loc='left')
    ax2.set_yscale('log')
    # Headroom so the time printed over the taller bar clears the title.
    ax2.set_ylim(top=max(times) * 4)
    for i, t in enumerate(times):
        ax2.text(i, t * 1.2, f"{t:.2f}s", ha='center', va='bottom',
                 fontsize=12)
    ax2.tick_params(axis='x', length=0)
    sns.despine(ax=ax2, bottom=True)

    plt.tight_layout()
    OUT_DIR_FIG.mkdir(parents=True, exist_ok=True)
    outfile = OUT_DIR_FIG / f"moments_ld_{n_pops}pop.png"
    fig.savefig(outfile, dpi=150, bbox_inches="tight")
    print(f"\nFigure saved to {outfile}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python multipop_ld_benchmark.py <n_pops>")
        sys.exit(1)
    n_pops = int(sys.argv[1])

    print(f"{n_pops}-population LD benchmark: pg_gpu vs moments")
    print("=" * 55)

    print("\nSimulating data ...")
    vcf_path, pop_path, pops = simulate_data(n_pops)

    print("\nComputing LD statistics ...")
    moments_stats, t_moments = run_moments(vcf_path, pop_path, pops, n_pops)
    gpu_stats, t_pg = run_pg_gpu(vcf_path, pop_path, pops)

    print("\nValidation:")
    mom, gpu, labels, stat_names = compare(moments_stats, gpu_stats)

    print("\nTiming:")
    print(f"  moments: {t_moments:.2f}s")
    print(f"  pg_gpu:  {t_pg:.3f}s")
    print(f"  Speedup: {t_moments/t_pg:.0f}x")

    plot_results(mom, gpu, labels, stat_names, t_moments, t_pg, n_pops)


if __name__ == "__main__":
    main()
