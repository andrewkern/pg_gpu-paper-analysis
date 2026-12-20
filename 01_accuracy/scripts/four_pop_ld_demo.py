#!/usr/bin/env python
"""
Four-population LD parsing validation: pg_gpu vs moments.

Recovered from ``pg_gpu/examples/four_pop_ld_demo.py`` (last present
in pg_gpu at the parent of commit d0a2cf8, before PR #61's examples
cleanup). Produces the paper's four-population LD validation figure.

Simulates replicate 1Mb regions under a balanced-tree isolation model
((pop0,pop1),(pop2,pop3)), computes 4-population LD statistics with
both pg_gpu and moments, and produces a two-panel figure:
  - Left: the relative difference of every value between the two parsers,
    one strip per statistic type, on a log axis
  - Right: each replicate's parsing time with each parser

The demographic model:
  - Ancestral pop (N=10,000) splits at T_deep=2000 gen into two clades
  - Each clade splits at T_shallow=500 gen (pure isolation, no migration)
  - Pop sizes: pop0=5k, pop1=15k, pop2=3k, pop3=20k

Produces:
  - 01_accuracy/figures/moments_ld_validation.pdf
  - 01_accuracy/tables/four_pop_ld_demo_data/  (scratch: VCFs, samples, recombination map)

Needs the ``moments`` pixi feature.

Usage:
    pixi run -e moments --manifest-path /home/adkern/pg_gpu/pixi.toml \\
        python 01_accuracy/scripts/four_pop_ld_demo.py
"""

import io
import os
import time
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import msprime
import demes
import moments
import moments.LD

from pg_gpu.moments_ld import compute_ld_statistics


# -- Parameters ---------------------------------------------------------------

NUM_REPS = 10
SEQ_LEN = 1_000_000
MUT_RATE = 1.5e-8
REC_RATE = 1.5e-8
SAMPLE_SIZE = 10  # diploid individuals per population
DATA_DIR = "01_accuracy/tables/four_pop_ld_demo_data"
FIG_DIR = "01_accuracy/figures"
POPS = ["pop0", "pop1", "pop2", "pop3"]
R_BINS = np.array([0, 1e-6, 2e-6, 5e-6, 1e-5, 2e-5, 5e-5,
                    1e-4, 2e-4, 5e-4, 1e-3])
SIM_WORKERS = 10


# -- Demographic model -------------------------------------------------------

def demographic_model():
    """Balanced tree: ((pop0,pop1),(pop2,pop3)), pure isolation."""
    b = demes.Builder()
    b.add_deme("anc", epochs=[dict(start_size=10000, end_time=2000)])
    b.add_deme("AB", ancestors=["anc"],
               epochs=[dict(start_size=10000, end_time=500)])
    b.add_deme("CD", ancestors=["anc"],
               epochs=[dict(start_size=10000, end_time=500)])
    b.add_deme("pop0", ancestors=["AB"], epochs=[dict(start_size=5000)])
    b.add_deme("pop1", ancestors=["AB"], epochs=[dict(start_size=15000)])
    b.add_deme("pop2", ancestors=["CD"], epochs=[dict(start_size=3000)])
    b.add_deme("pop3", ancestors=["CD"], epochs=[dict(start_size=20000)])
    return b.resolve()


# -- Simulation ---------------------------------------------------------------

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


def _simulate_one(args):
    """Worker for parallel simulation."""
    ii, demog = args
    ts = msprime.sim_ancestry(
        {p: SAMPLE_SIZE for p in POPS},
        demography=demog,
        sequence_length=SEQ_LEN,
        recombination_rate=REC_RATE,
        random_seed=123 + ii,
    )
    ts = msprime.sim_mutations(ts, rate=MUT_RATE, random_seed=ii + 100)
    vcf_path = os.path.join(DATA_DIR, f"rep_{ii}.vcf")
    _write_single_alt_vcf(ts, vcf_path, allow_position_zero=True)
    return ii


def simulate_data():
    """Simulate replicate regions with msprime."""
    from multiprocessing import Pool
    os.makedirs(DATA_DIR, exist_ok=True)

    g = demographic_model()
    demog = msprime.Demography.from_demes(g)

    print(f"Simulating {NUM_REPS} x {SEQ_LEN/1e6:.0f}Mb regions "
          f"(4 pops, {SIM_WORKERS} workers) ...")
    work = [(ii, demog) for ii in range(NUM_REPS)]
    with Pool(SIM_WORKERS) as pool:
        list(pool.map(_simulate_one, work))

    # Write samples file
    with open(os.path.join(DATA_DIR, "samples.txt"), "w") as f:
        f.write("sample\tpop\n")
        for pop_idx, pop_name in enumerate(POPS):
            for ind in range(SAMPLE_SIZE):
                sample_id = pop_idx * SAMPLE_SIZE + ind
                f.write(f"tsk_{sample_id}\t{pop_name}\n")

    # Write flat recombination map
    with open(os.path.join(DATA_DIR, "flat_map.txt"), "w") as f:
        f.write("pos\tMap(cM)\n")
        f.write("0\t0\n")
        f.write(f"{SEQ_LEN}\t{REC_RATE * SEQ_LEN * 100}\n")


# -- Parsing ------------------------------------------------------------------


def parse_all(n_reps):
    """Parse LD statistics with both pg_gpu and moments (serial).

    Returns per-replicate timings for both parsers.
    """
    pop_file = os.path.join(DATA_DIR, "samples.txt")
    rec_map = os.path.join(DATA_DIR, "flat_map.txt")

    # pg_gpu (serial)
    gpu_stats = {}
    gpu_times = []
    for ii in range(n_reps):
        vcf_path = os.path.join(DATA_DIR, f"rep_{ii}.vcf")
        t0 = time.time()
        gpu_stats[ii] = compute_ld_statistics(
            vcf_path, rec_map_file=rec_map, pop_file=pop_file,
            pops=POPS, r_bins=R_BINS, report=False,
            use_genotypes=False,
        )
        gpu_times.append(time.time() - t0)
    t_gpu = sum(gpu_times)
    print(f"  pg_gpu:  {n_reps} reps in {t_gpu:.1f}s "
          f"({np.mean(gpu_times):.2f} +/- {np.std(gpu_times):.2f}s per rep)")

    # moments (serial)
    mom_stats = {}
    mom_times = []
    for ii in range(n_reps):
        vcf_path = os.path.join(DATA_DIR, f"rep_{ii}.vcf")
        t0 = time.time()
        mom_stats[ii] = moments.LD.Parsing.compute_ld_statistics(
            vcf_path, rec_map_file=rec_map, pop_file=pop_file,
            pops=POPS, r_bins=R_BINS, report=False,
            use_genotypes=False,
        )
        mom_times.append(time.time() - t0)
        print(f"    rep {ii}: {mom_times[-1]:.1f}s", flush=True)
    t_mom = sum(mom_times)
    print(f"  moments: {n_reps} reps in {t_mom:.1f}s "
          f"({np.mean(mom_times):.1f} +/- {np.std(mom_times):.1f}s per rep)")

    return gpu_stats, mom_stats, gpu_times, mom_times


# -- Plotting -----------------------------------------------------------------

# Statistic types, top to bottom, with the colour and marker each has in the
# other moments-LD figures (H, which those do not show, in gray).
TYPE_STYLE = {
    "DD": (r"$D^2$", "#000000", "o"),
    "Dz": (r"$Dz$", "#56B4E9", "s"),
    "pi2": (r"$\pi_2$", "#E69F00", "^"),
    "H": (r"$H$", "#999999", "D"),
}
TOOL_COLORS = {"pg_gpu": "#0072B2", "moments": "#CC79A7"}
# A value on which the two parsers agree exactly is drawn at this position,
# left of a break in the log axis, since a log axis has no zero.
EXACT_AT = 1e-17
# The manuscript includes Figure S7 at 0.85 of its 6.5 in text width, so
# the figure is drawn at that width and its type prints at the size set.
FIG_SIZE = (5.5, 2.5)


def relative_differences(gpu_stats, mom_stats):
    """Per statistic type, |pg_gpu - moments| / |moments| for every value of
    every replicate and bin. The last entry of 'sums' holds the H
    statistics; the others hold the LD statistics in 'stats'[0] order."""
    ld_types = [n.split("_")[0] for n in gpu_stats[0]["stats"][0]]
    diffs = {t: [] for t in TYPE_STYLE}
    for rep in gpu_stats:
        for g, m in zip(gpu_stats[rep]["sums"], mom_stats[rep]["sums"]):
            g, m = np.asarray(g, float), np.asarray(m, float)
            types = ld_types if len(g) == len(ld_types) else ["H"] * len(g)
            for t, x, y in zip(types, g, m):
                if abs(y) > 1e-15:
                    diffs[t].append(abs(x - y) / abs(y))
    return {t: np.array(v) for t, v in diffs.items()}


def plot_validation(gpu_stats, mom_stats, n_reps, gpu_times, mom_times,
                    output):
    """Left: the relative difference of every value between the two
    parsers, one strip per statistic type, on a log axis. Right: each
    replicate's parsing time with each parser, joined by a line."""
    diffs = relative_differences(gpu_stats, mom_stats)
    rng = np.random.default_rng(0)
    with plt.rc_context({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.linewidth": 0.6,
                         "pdf.fonttype": 42}):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIG_SIZE, layout="constrained",
                                       gridspec_kw={"width_ratios": [2.2, 1]})

        for i, (t, (label, color, marker)) in enumerate(TYPE_STYLE.items()):
            d = np.where(diffs[t] == 0, EXACT_AT, diffs[t])
            y = len(TYPE_STYLE) - 1 - i + rng.uniform(-0.3, 0.3, len(d))
            ax1.scatter(d, y, s=2, color=color, marker=marker, alpha=0.35,
                        linewidths=0, rasterized=True)
        ax1.set_xscale("log")
        eps = np.finfo(float).eps
        ax1.axvline(eps, color="0.4", linestyle=":", linewidth=0.8)
        ax1.annotate(r"machine $\epsilon$", xy=(eps, 1), xycoords=("data", "axes fraction"),
                     xytext=(3, -3), textcoords="offset points", ha="left", va="top",
                     fontsize=7, color="0.3")
        ax1.set_xlim(EXACT_AT / 3, 1e-10)
        ticks = [EXACT_AT, 1e-16, 1e-14, 1e-12, 1e-10]
        ax1.set_xticks(ticks)
        ax1.set_xticklabels(["0"] + [f"$10^{{{int(np.log10(t))}}}$" for t in ticks[1:]])
        ax1.minorticks_off()
        # A short gap in the x axis between the exact values and 1e-16.
        ax1.axvspan(EXACT_AT * 2.2, EXACT_AT * 4.5, color="white", zorder=3, clip_on=False,
                    ymin=-0.02, ymax=0.02)
        ax1.set_yticks(range(len(TYPE_STYLE)))
        ax1.set_yticklabels([v[0] for v in reversed(TYPE_STYLE.values())])
        ax1.tick_params(axis="y", length=0)
        ax1.set_ylim(-0.6, len(TYPE_STYLE) - 0.4)
        ax1.set_xlabel("Relative difference, pg_gpu vs. moments")

        gpu_arr, mom_arr = np.array(gpu_times), np.array(mom_times)
        for g, m in zip(gpu_arr, mom_arr):
            ax2.plot([0, 1], [m, g], color="0.75", linewidth=0.6, zorder=1)
        ax2.scatter(np.zeros(n_reps), mom_arr, s=10, color=TOOL_COLORS["moments"], zorder=2)
        ax2.scatter(np.ones(n_reps), gpu_arr, s=10, color=TOOL_COLORS["pg_gpu"], zorder=2)
        ax2.set_yscale("log")
        ax2.set_xticks([0, 1])
        ax2.set_xticklabels(["moments", "pg_gpu"])
        ax2.set_xlim(-0.4, 1.4)
        ax2.set_ylabel("Parsing time per replicate (s)")
        speedup = mom_arr / gpu_arr
        ax2.annotate(f"{speedup.mean():.0f}" r"$\times$ faster" "\n" f"(SD {speedup.std():.0f}" r"$\times$)",
                     xy=(0.5, np.sqrt(mom_arr.mean() * gpu_arr.mean())), ha="center",
                     va="center", fontsize=7)

        fig.savefig(output, dpi=300)
        plt.close(fig)
    print(f"  Saved to {output}")


# -- Main ---------------------------------------------------------------------

def main():
    print("=" * 66)
    print("Four-Population LD Parsing Validation: pg_gpu vs moments")
    print("=" * 66)

    cache_file = os.path.join(DATA_DIR, "ld_stats_cache.pkl")

    if not os.path.exists(cache_file):
        simulate_data()

        print(f"\nParsing LD statistics ({len(R_BINS)-1} bins, "
              f"{len(POPS)} pops) ...")
        gpu_stats, mom_stats, gpu_times, mom_times = parse_all(NUM_REPS)

        with open(cache_file, "wb") as f:
            pickle.dump({
                'gpu': gpu_stats, 'moments': mom_stats,
                'gpu_times': gpu_times, 'mom_times': mom_times,
            }, f)
    else:
        print(f"\nLoading cached LD statistics from {cache_file}")
        with open(cache_file, "rb") as f:
            cache = pickle.load(f)
        gpu_stats = cache['gpu']
        mom_stats = cache['moments']
        gpu_times = cache['gpu_times']
        mom_times = cache['mom_times']

    # Print comparison summary
    ld_names = gpu_stats[0]['stats'][0]
    n_sums = len(gpu_stats[0]['sums'])
    max_rel_err = 0.0
    for rep in range(NUM_REPS):
        for b in range(n_sums):
            gv = np.array(gpu_stats[rep]['sums'][b])
            mv = np.array(mom_stats[rep]['sums'][b])
            nz = np.abs(mv) > 1e-15
            if nz.any():
                rel = np.max(np.abs(gv[nz] - mv[nz]) / np.abs(mv[nz]))
                max_rel_err = max(max_rel_err, rel)

    gpu_arr = np.array(gpu_times)
    mom_arr = np.array(mom_times)
    per_rep_speedup = mom_arr / gpu_arr

    n_bins = len(gpu_stats[0]['bins'])
    print(f"\n  {NUM_REPS} replicates, {n_bins} bins, "
          f"{len(ld_names)} LD stats")
    print(f"  Max relative error: {max_rel_err:.2e}")
    if max_rel_err < 1e-6:
        print("  PASS: pg_gpu and moments produce identical LD statistics")

    print(f"\n  pg_gpu:  {np.mean(gpu_arr):.2f} +/- "
          f"{np.std(gpu_arr):.2f}s per rep")
    print(f"  moments: {np.mean(mom_arr):.1f} +/- "
          f"{np.std(mom_arr):.1f}s per rep")
    print(f"  Speedup: {np.mean(per_rep_speedup):.0f}x +/- "
          f"{np.std(per_rep_speedup):.0f}x")

    # Plot
    print("\nPlotting ...")
    os.makedirs(FIG_DIR, exist_ok=True)
    outfile = os.path.join(FIG_DIR, "moments_ld_validation.pdf")
    plot_validation(gpu_stats, mom_stats, NUM_REPS, gpu_times, mom_times,
                    outfile)


if __name__ == "__main__":
    main()
