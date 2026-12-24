#!/usr/bin/env python
"""
Performance comparison: pg_gpu vs scikit-allel vs PLINK2 on simulated data.

Uses msprime to simulate a two-population model, then benchmarks
shared statistics across all three tools on identical data.

Produces:
  - tables/benchmark_simulated.csv
  - figures/benchmark_simulated.pdf

With --replot, rebuilds the figure from the committed
tables/benchmark_simulated.csv without timing anything; that mode needs
no GPU and does not rewrite the table.

With --plink-from-file, times only pg_gpu and PLINK2 for the two
statistics both compute, each from a file to the result, and writes
tables/benchmark_plink_from_file.csv; it rewrites nothing else.
"""

import argparse
import os
import time
import tempfile
import subprocess
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# The simulation and timing imports (msprime, scikit-allel, CuPy, pg_gpu)
# live in the functions that time things, so --replot runs without a GPU.

OUT_DIR_FIG = "02_performance/figures"
OUT_DIR_TBL = "02_performance/tables"

PLINK2 = os.path.expanduser("~/bin/plink2")
N_DIP = 500  # diploid individuals per population
TABLE = f"{OUT_DIR_TBL}/benchmark_simulated.csv"
TABLE_FROM_FILE = f"{OUT_DIR_TBL}/benchmark_plink_from_file.csv"
FIGURE = f"{OUT_DIR_FIG}/benchmark_simulated.pdf"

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


def simulate():
    """Simulate two-population data."""
    import msprime
    print("Simulating data...", flush=True)
    demography = msprime.Demography()
    demography.add_population(name="pop1", initial_size=10_000)
    demography.add_population(name="pop2", initial_size=10_000)
    demography.add_population(name="anc", initial_size=10_000)
    demography.add_population_split(time=1000, derived=["pop1", "pop2"],
                                     ancestral="anc")
    ts = msprime.sim_ancestry(
        samples={"pop1": N_DIP, "pop2": N_DIP},
        sequence_length=10_000_000,
        recombination_rate=1e-8,
        demography=demography,
        random_seed=42, ploidy=2)
    ts = msprime.sim_mutations(ts, rate=1e-8, random_seed=42)
    print(f"  {ts.num_samples} haplotypes, {ts.num_mutations:,} variants")
    return ts


def export_vcf_and_plink(hm, tmpdir):
    """Export HaplotypeMatrix to VCF and PLINK bed."""
    import cupy as cp
    # Host copies: the loop below reads one element at a time, which on a
    # GPU array is one device-to-host copy per genotype.
    hap = cp.asnumpy(cp.asarray(hm.haplotypes))
    n_hap, n_var = hap.shape
    n_ind = n_hap // 2
    pos = cp.asnumpy(cp.asarray(hm.positions))

    vcf_path = os.path.join(tmpdir, "data.vcf")
    with open(vcf_path, 'w') as f:
        f.write("##fileformat=VCFv4.1\n")
        f.write("##contig=<ID=1>\n")
        f.write("##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n")
        f.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT")
        for i in range(n_ind):
            f.write(f"\tind{i}")
        f.write("\n")
        for j in range(n_var):
            f.write(f"1\t{int(pos[j])}\tsnp{j}\tA\tT\t.\tPASS\t.\tGT")
            for i in range(n_ind):
                f.write(f"\t{int(hap[2*i,j])}|{int(hap[2*i+1,j])}")
            f.write("\n")

    prefix = os.path.join(tmpdir, "data")
    subprocess.run([PLINK2, "--vcf", vcf_path, "--make-bed",
                    "--out", prefix, "--allow-extra-chr"],
                   capture_output=True, check=True)

    # Pop file for FST
    pop_path = os.path.join(tmpdir, "pops.txt")
    with open(pop_path, 'w') as f:
        f.write("#FID\tIID\tPOP\n")
        for i in range(n_ind):
            pop = "pop1" if i < N_DIP else "pop2"
            f.write(f"0\tind{i}\t{pop}\n")

    return prefix, pop_path


def bench(fn, n_warmup=1, n_iter=3, sync_gpu=False):
    """Time a function, return median."""
    import cupy as cp
    for _ in range(n_warmup):
        fn()
        if sync_gpu:
            cp.cuda.Stream.null.synchronize()
    times = []
    for _ in range(n_iter):
        if sync_gpu:
            cp.cuda.Stream.null.synchronize()
        t0 = time.perf_counter()
        fn()
        if sync_gpu:
            cp.cuda.Stream.null.synchronize()
        times.append(time.perf_counter() - t0)
    return np.median(times)


def make_figure(df, outpath):
    """Grouped horizontal bars of wall-clock time per statistic and tool."""
    has_plink = 'plink_s' in df.columns and df['plink_s'].notna().any()

    sns.set_theme(style="ticks", context="paper", font_scale=1.3)
    fig, ax = plt.subplots(figsize=(7.2, 0.55 * len(df) + 1.2))

    y = np.arange(len(df))
    series = [('pg_gpu_s', 'pg_gpu'), ('allel_s', 'scikit-allel')]
    if has_plink:
        series.append(('plink_s', 'PLINK2'))
    h = 0.8 / len(series)
    for i, (col, tool) in enumerate(series):
        # PLINK2 times only some statistics; its missing bars are left out
        # rather than drawn at zero, which a log axis cannot show.
        ax.barh(y + (i - (len(series) - 1) / 2) * h, df[col], h,
                label=tool, color=TOOL_COLORS[tool], linewidth=0)

    ax.set_xscale('log')
    ax.set_xlabel('Wall-clock time (s)')
    # Offsetting a spine resets its tick labels, so despine before they
    # are set.
    sns.despine(ax=ax, offset=4)
    ax.spines['left'].set_visible(False)
    ax.set_yticks(y)
    ax.set_yticklabels(df['statistic'])
    ax.tick_params(axis='y', length=0)
    ax.set_ylim(len(df) - 0.5, -0.5)
    ax.legend(frameon=False, loc='lower right', bbox_to_anchor=(1, 1),
              ncol=len(series), handlelength=1, borderaxespad=0)
    ax.set_title('Simulated data', loc='left')
    fig.tight_layout()
    fig.savefig(outpath, bbox_inches='tight')
    print(f"Figure saved to {outpath}")


def simulated_matrix():
    """The simulated data as a HaplotypeMatrix of sites whose present
    alleles are exactly 0 and 1, with the two populations set."""
    import cupy as cp
    from pg_gpu import HaplotypeMatrix

    ts = simulate()
    hm = HaplotypeMatrix.from_ts(ts)
    # Sites whose present alleles are exactly 0 and 1, which PLINK, VCF
    # export, scikit-allel and moments assume. restrict_to_biallelic would
    # also keep a two-allele site coded 0/2 or 1/2.
    h = cp.asarray(hm.haplotypes)
    keep = (h <= 1).all(axis=0) & (h == 0).any(axis=0) & (h == 1).any(axis=0)
    hm = hm.filter(variants=cp.asnumpy(keep), drop_all_missing=False)
    n_hap = hm.num_haplotypes
    n_half = n_hap // 2
    hm.sample_sets = {
        "pop1": list(range(n_half)),
        "pop2": list(range(n_half, n_hap)),
    }
    print(f"  {n_hap} haplotypes x {hm.num_variants:,} biallelic variants")
    return hm


def time_command(cmd, n_iter=3):
    """Median wall time of a command, after one untimed run."""
    subprocess.run(cmd, capture_output=True, check=True)
    times = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        subprocess.run(cmd, capture_output=True, check=True)
        times.append(time.perf_counter() - t0)
    return np.median(times)


def run_plink_from_file():
    """Time pg_gpu and PLINK2 from a file to the result, for the two
    statistics both compute: Hudson FST and a 10-component PCA.

    Each tool reads its input inside the timed call, so the times compare
    like with like. Two inputs: the same VCF for both tools, and each
    tool's own binary format (PLINK2 a .bed, pg_gpu a VCZ store). The
    files are in the page cache for both tools: each call is timed after
    one untimed call. A PLINK2 time also holds the start of its process.
    """
    import cupy as cp
    from pg_gpu import GenotypeMatrix, HaplotypeMatrix, decomposition, divergence

    hm = simulated_matrix()
    n_half = hm.num_haplotypes // 2
    pops = {"pop1": list(range(n_half)), "pop2": list(range(n_half, 2 * n_half))}
    tmpdir = tempfile.mkdtemp()
    prefix, pop_path = export_vcf_and_plink(hm, tmpdir)
    vcf_path = os.path.join(tmpdir, "data.vcf")
    vcz_path = os.path.join(tmpdir, "data.vcz")
    # to_zarr writes the contig fields that from_zarr needs only when it is
    # given a contig name; the VCF names the contig "1".
    hm.to_zarr(vcz_path, contig_name="1")
    del hm

    def pg_fst(load, path):
        def run():
            m = load(path)
            m.sample_sets = pops
            return float(divergence.fst_hudson(m, "pop1", "pop2"))
        return run

    def pg_pca(load, path):
        return lambda: cp.asnumpy(cp.asarray(
            decomposition.pca_dosage(load(path), n_components=10)[0]))

    def plink(source, *args):
        return [PLINK2, *source, *args, "--allow-extra-chr",
                "--out", os.path.join(tmpdir, "from_file")]

    inputs = {
        "same VCF": (HaplotypeMatrix.from_vcf, GenotypeMatrix.from_vcf, vcf_path,
                     ["--vcf", vcf_path]),
        "own binary format": (HaplotypeMatrix.from_zarr, GenotypeMatrix.from_zarr,
                              vcz_path, ["--bfile", prefix]),
    }
    rows = []
    for label, (load_hap, load_geno, path, source) in inputs.items():
        for stat, pg_fn, cmd in (
                ("fst_hudson", pg_fst(load_hap, path),
                 plink(source, "--fst", "POP", "--pheno", pop_path)),
                ("pca (10 PCs)", pg_pca(load_geno, path), plink(source, "--pca", "10"))):
            t_pg = bench(pg_fn, sync_gpu=True)
            t_plink = time_command(cmd)
            rows.append({"statistic": stat, "input": label,
                         "pg_gpu_s": t_pg, "plink_s": t_plink})
            print(f"  {stat:>14s} from {label:<18s} pg_gpu {t_pg:8.4f}s  "
                  f"PLINK2 {t_plink:8.4f}s  ({t_plink / t_pg:.1f}x)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(TABLE_FROM_FILE, index=False)
    print(f"\nSaved to {TABLE_FROM_FILE}")
    import shutil
    shutil.rmtree(tmpdir, ignore_errors=True)
    return df


def run_benchmarks():
    """Simulate the data, time each tool, and write the table."""
    import allel
    import cupy as cp
    from pg_gpu import (GenotypeMatrix, HaplotypeMatrix, diversity,
                        divergence, decomposition, sfs)

    hm = simulated_matrix()
    n_hap = hm.num_haplotypes

    # Build allel objects
    # The site filters return a matrix on the GPU; scikit-allel needs host arrays.
    hap_np = cp.asnumpy(cp.asarray(hm.haplotypes))
    pos_np = cp.asnumpy(cp.asarray(hm.positions))
    gt = np.stack([hap_np[0::2], hap_np[1::2]], axis=-1).transpose(1, 0, 2)
    g = allel.GenotypeArray(gt)
    pos_allel = allel.SortedIndex(pos_np)
    pop1_dip = list(range(N_DIP))
    pop2_dip = list(range(N_DIP, 2 * N_DIP))

    # Transfer pg_gpu to GPU. The diploid GenotypeMatrix for pca_dosage is
    # built here, outside the timed calls, as g is for scikit-allel.
    hm.transfer_to_gpu()
    gm = GenotypeMatrix.from_haplotype_matrix(hm)
    gm.transfer_to_gpu()
    cp.cuda.Stream.null.synchronize()

    # Export for PLINK
    tmpdir = tempfile.mkdtemp()
    print("Exporting to PLINK format...", flush=True)
    t0 = time.time()
    prefix, pop_path = export_vcf_and_plink(hm, tmpdir)
    print(f"  Export: {time.time()-t0:.1f}s")

    rows = []

    def add(name, pg_fn, al_fn, plink_cmd=None):
        t_pg = bench(pg_fn, sync_gpu=True)
        t_al = bench(al_fn, sync_gpu=False)

        t_plink = None
        if plink_cmd:
            # Warmup
            subprocess.run(plink_cmd, capture_output=True)
            times = []
            for _ in range(3):
                t0 = time.perf_counter()
                subprocess.run(plink_cmd, capture_output=True)
                times.append(time.perf_counter() - t0)
            t_plink = np.median(times)

        row = {"statistic": name, "pg_gpu_s": t_pg, "allel_s": t_al}
        if t_plink is not None:
            row["plink_s"] = t_plink
        rows.append(row)

        pg_str = f"{t_pg:.4f}s"
        al_str = f"{t_al:.4f}s"
        pk_str = f"{t_plink:.4f}s" if t_plink else "---"
        sp_al = f"{t_al/t_pg:.0f}x" if t_pg > 0 else "---"
        sp_pk = f"{t_plink/t_pg:.0f}x" if t_plink and t_pg > 0 else "---"
        print(f"  {name:<25s} pg={pg_str:>9s}  al={al_str:>9s}  pk={pk_str:>9s}  "
              f"vs_al={sp_al:>6s}  vs_pk={sp_pk:>6s}")

    print(f"\n{'Benchmarks':>25s} {'pg_gpu':>9s}  {'allel':>9s}  {'plink':>9s}  "
          f"{'vs_al':>6s}  {'vs_pk':>6s}")
    print("-" * 85)

    # --- Diversity ---
    add("pi",
        lambda: diversity.pi(hm, population="pop1"),
        lambda: np.nansum(allel.mean_pairwise_difference(
            g.count_alleles(subpop=pop1_dip))))

    add("theta_w",
        lambda: diversity.theta_w(hm, population="pop1"),
        lambda: allel.watterson_theta(pos_allel,
            g.count_alleles(subpop=pop1_dip)))

    add("tajimas_d",
        lambda: diversity.tajimas_d(hm, population="pop1"),
        lambda: allel.tajima_d(g.count_alleles(subpop=pop1_dip)))

    # --- Divergence ---
    fst_plink_cmd = [PLINK2, "--bfile", prefix, "--fst", "POP",
                     "--pheno", pop_path, "--out", os.path.join(tmpdir, "fst_bench"),
                     "--allow-extra-chr"]
    add("fst_hudson",
        lambda: divergence.fst_hudson(hm, "pop1", "pop2"),
        lambda: allel.hudson_fst(
            g.count_alleles(subpop=pop1_dip),
            g.count_alleles(subpop=pop2_dip)),
        plink_cmd=fst_plink_cmd)

    add("fst_wc",
        lambda: divergence.fst_weir_cockerham(hm, "pop1", "pop2"),
        lambda: allel.weir_cockerham_fst(g, [pop1_dip, pop2_dip]))

    add("dxy",
        lambda: divergence.dxy(hm, "pop1", "pop2"),
        lambda: allel.sequence_divergence(pos_np,
            g.count_alleles(subpop=pop1_dip),
            g.count_alleles(subpop=pop2_dip)))

    # --- SFS ---
    add("sfs",
        lambda: sfs.sfs(hm, population="pop1"),
        lambda: allel.sfs(g.count_alleles(subpop=pop1_dip)[:, 1]))

    # --- PCA ---
    pca_plink_cmd = [PLINK2, "--bfile", prefix, "--pca", "10",
                     "--out", os.path.join(tmpdir, "pca_bench"),
                     "--allow-extra-chr"]
    add("pca (10 PCs)",
        lambda: decomposition.pca_dosage(gm, n_components=10),
        lambda: allel.pca(g.to_n_alt(), n_components=10, scaler='patterson'),
        plink_cmd=pca_plink_cmd)

    # --- Heterozygosity ---
    add("het_expected",
        lambda: diversity.heterozygosity_expected(hm, population="pop1"),
        lambda: allel.heterozygosity_expected(
            g.count_alleles(subpop=pop1_dip).to_frequencies(), ploidy=2))

    add("het_observed",
        lambda: diversity.heterozygosity_observed(hm, population="pop1"),
        lambda: allel.heterozygosity_observed(g.subset(sel1=pop1_dip)))

    # --- Results ---
    df = pd.DataFrame(rows)
    df.to_csv(TABLE, index=False)
    print(f"\nSaved to {TABLE}")

    # Cleanup
    import shutil
    shutil.rmtree(tmpdir, ignore_errors=True)
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--replot", action="store_true",
                        help="rebuild the figure from "
                             "tables/benchmark_simulated.csv without timing "
                             "anything")
    parser.add_argument("--plink-from-file", action="store_true",
                        help="time only pg_gpu and PLINK2, each from a file "
                             "to the result, into "
                             "tables/benchmark_plink_from_file.csv")
    args = parser.parse_args()
    if args.plink_from_file:
        run_plink_from_file()
        return

    # The replot reads the table but never writes it back, so the committed
    # timings keep every digit.
    df = pd.read_csv(TABLE) if args.replot else run_benchmarks()
    make_figure(df, FIGURE)


if __name__ == "__main__":
    main()
