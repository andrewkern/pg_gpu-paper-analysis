#!/usr/bin/env python
"""
End-to-end pg_gpu workflow on Ag1000G Phase 3 chromosome 3R.

Demonstrates the full catalog of windowed statistics on real data
with missing genotypes. Loads the phased store, assigns populations,
computes diversity, divergence, selection, and SFS statistics in
windows, times each step, then draws the multi-panel genome scan
(Figure 2 of the paper).

Produces:
  - tables/ag1000g_workflow_timing.csv
  - tables/ag1000g_genome_scan_data.npz   the values the figure plots
  - figures/ag1000g_genome_scan.pdf
  - figures/ag1000g_genome_scan.png

Modes:
  (default)       time every step, write the timing table, and draw.
  --figure-only   compute the statistics and draw, but keep the committed
                  timing table, so the figure's timing panel shows timings
                  from a run on a quiet host.
  --replot        draw from tables/ag1000g_genome_scan_data.npz and the
                  timing table, with no GPU work.
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import seaborn as sns

OUT_DIR_FIG = "05_application/figures"
OUT_DIR_TBL = "05_application/tables"
TIMING_CSV = f"{OUT_DIR_TBL}/ag1000g_workflow_timing.csv"
PLOT_DATA = f"{OUT_DIR_TBL}/ag1000g_genome_scan_data.npz"

# Ag1000G Ag3.0 data root; AG1000G_ROOT points elsewhere on another host.
AG3 = os.environ.get("AG1000G_ROOT", "/sietch_colab/data_share/Ag1000G/Ag3.0")
ZARR_PATH = os.path.join(AG3, "vcf/phased_vcf/AgamP3.phased.zarr")
# Canonical accessibility bitmask (boolean ndarray, 1-based offset).
# The sibling singer-test/*.mask.bed files are the inaccessible complement of
# this array and have inverted polarity -- do not use them as accessibility input.
MASK_NPZ = os.path.join(AG3, "args_trees/singer/agp3.is_accessible.txt.npz")
CHROM = "3R"
N_DIP_PER_POP = 100
WINDOW_SIZE = 100_000
STEP_SIZE = 10_000
# Garud's H on its own grid of SNP-count windows, as in Miles et al. 2017.
H12_WINDOW_SNPS = 1000
H12_STEP_SNPS = 200

# Gste cluster (glutathione S-transferase epsilon), 3R:28.48-28.60 Mb.
GSTE_START_MB = 28.48
GSTE_END_MB = 28.60


def load_data():
    """Load full chromosome arm from Ag1000G."""
    from pg_gpu import HaplotypeMatrix
    from pg_gpu.accessible import AccessibleMask
    import zarr

    print(f"Loading {CHROM} from Ag1000G...", flush=True)
    t0 = time.time()

    store = zarr.open_group(ZARR_PATH, mode='r')
    chrom_grp = store[CHROM]
    positions = np.array(chrom_grp['variants/POS'])
    gt = np.array(chrom_grp['calldata/GT'])
    n_var, n_samp, _ = gt.shape

    haplotypes = np.empty((n_var, 2 * n_samp), dtype=gt.dtype)
    haplotypes[:, :n_samp] = gt[:, :, 0]
    haplotypes[:, n_samp:] = gt[:, :, 1]
    haplotypes = haplotypes.T
    del gt

    hm = HaplotypeMatrix(
        haplotypes, positions,
        chrom_start=int(positions[0]),
        chrom_end=int(positions[-1]),
        phased=True)

    # Load biologically meaningful population assignments
    pop_path = "05_application/tables/population_assignments.json"
    with open(pop_path) as f:
        pops = json.load(f)
    hm.sample_sets = {
        "west_africa": pops["west_africa"],
        "east_africa": pops["east_africa"],
    }

    # Attach accessibility mask from the canonical bitmask npz (offset=1
    # because mask[0] represents 1-based position 1).
    acc_arr = np.load(MASK_NPZ)[f"access_{CHROM}"]
    hm.set_accessible_mask(AccessibleMask(acc_arr, offset=1))

    t_load = time.time() - t0
    print(f"  {hm.num_haplotypes} haplotypes x {hm.num_variants:,} variants "
          f"({hm.n_total_sites:,} accessible bases, {t_load:.0f}s)")
    return hm, t_load


def timed(name, fn, timings):
    """Run fn, record timing, return result."""
    import cupy as cp
    cp.cuda.Stream.null.synchronize()
    t0 = time.perf_counter()
    result = fn()
    cp.cuda.Stream.null.synchronize()
    elapsed = time.perf_counter() - t0
    timings.append({"step": name, "time_s": elapsed})
    print(f"  {name}: {elapsed:.2f}s", flush=True)
    return result


def compute(hm, t_load):
    """Time every step of the workflow; return the plot data and timings."""
    import cupy as cp
    from pg_gpu import diversity, divergence, selection, sfs, windowed_analysis

    timings = [{"step": "load_data", "time_s": t_load}]

    # Transfer to GPU
    print("\nTransfer to GPU...", flush=True)
    t0 = time.time()
    hm.transfer_to_gpu()
    cp.cuda.Stream.null.synchronize()
    t_xfer = time.time() - t0
    timings.append({"step": "gpu_transfer", "time_s": t_xfer})
    print(f"  {t_xfer:.1f}s", flush=True)

    # Warmup
    _ = diversity.pi(hm, population="west_africa")
    cp.cuda.Stream.null.synchronize()

    # =========================================================================
    # Windowed statistics: the full catalog
    # =========================================================================
    print(f"\nWindowed statistics ({WINDOW_SIZE // 1000}kb windows):", flush=True)

    # --- Single-population diversity ---
    df_div = timed("diversity (pi, theta_w, tajimas_d, theta_h, theta_l)",
        lambda: windowed_analysis(hm, window_size=WINDOW_SIZE, step_size=STEP_SIZE,
            statistics=['pi', 'theta_w', 'tajimas_d', 'theta_h', 'theta_l',
                        'segregating_sites', 'singletons', 'max_daf'],
            populations=['west_africa']),
        timings)

    # --- Neutrality tests ---
    df_neut = timed("neutrality tests (fay_wu_h, normalized_fay_wu_h, zeng_e)",
        lambda: windowed_analysis(hm, window_size=WINDOW_SIZE, step_size=STEP_SIZE,
            statistics=['fay_wu_h', 'normalized_fay_wu_h', 'zeng_e'],
            populations=['west_africa']),
        timings)

    # --- Two-population divergence ---
    df_div2 = timed("divergence (fst, fst_wc, dxy, da)",
        lambda: windowed_analysis(hm, window_size=WINDOW_SIZE, step_size=STEP_SIZE,
            statistics=['fst', 'fst_wc', 'dxy', 'da'],
            populations=['west_africa', 'east_africa']),
        timings)

    # --- Garud's H ---
    timed("garud_h (h1, h12, h123, h2h1)",
        lambda: windowed_analysis(hm, window_size=WINDOW_SIZE, step_size=STEP_SIZE,
            statistics=['garud_h1', 'garud_h12', 'garud_h123', 'garud_h2h1'],
            populations=['west_africa']),
        timings)

    # --- nSL ---
    try:
        timed("mean_nsl",
            lambda: windowed_analysis(hm, window_size=WINDOW_SIZE, step_size=STEP_SIZE,
                statistics=['mean_nsl'],
                populations=['west_africa']),
            timings)
    except cp.cuda.memory.OutOfMemoryError:
        print("  mean_nsl: OOM at full-arm scale, skipping", flush=True)

    # --- Scalar statistics ---
    print("\nScalar statistics:", flush=True)
    timed("pi(pop1)", lambda: diversity.pi(hm, population="west_africa"), timings)
    timed("pi(pop2)", lambda: diversity.pi(hm, population="east_africa"), timings)
    timed("tajimas_d(pop1)",
          lambda: diversity.tajimas_d(hm, population="west_africa"), timings)
    timed("fst_hudson(pop1, pop2)",
          lambda: divergence.fst_hudson(hm, "west_africa", "east_africa"), timings)
    timed("dxy(pop1, pop2)",
          lambda: divergence.dxy(hm, "west_africa", "east_africa"), timings)

    # --- SFS ---
    print("\nSFS:", flush=True)
    sfs_west = timed("sfs(pop1)",
        lambda: sfs.sfs(hm, population="west_africa"), timings)
    jsfs = timed("joint_sfs(pop1, pop2)",
        lambda: sfs.joint_sfs(hm, pop1="west_africa", pop2="east_africa"), timings)

    # --- Total ---
    total_compute = sum(t["time_s"] for t in timings
                        if t["step"] not in ("load_data", "gpu_transfer"))
    total_all = sum(t["time_s"] for t in timings)
    timings.append({"step": "TOTAL_COMPUTE", "time_s": total_compute})
    timings.append({"step": "TOTAL_WITH_IO", "time_s": total_all})
    print(f"\nTotal compute: {total_compute:.1f}s")
    print(f"Total with I/O: {total_all:.1f}s")

    # Plot-only values, outside the timed steps.
    sfs_east = sfs.sfs(hm, population="east_africa")
    h1, h12, h123, h2h1 = selection.moving_garud_h(
        hm, size=H12_WINDOW_SNPS, step=H12_STEP_SNPS, population='west_africa')
    pos = cp.asnumpy(cp.asarray(hm.positions))
    starts = np.arange(len(h12)) * H12_STEP_SNPS
    h12_centers = (pos[starts] + pos[starts + H12_WINDOW_SNPS - 1]) / 2

    def host(a):
        # Results may live on the GPU; the saved data and the plot need NumPy.
        return cp.asnumpy(a) if isinstance(a, cp.ndarray) else np.asarray(a)

    data = {
        'n_hap': hm.num_haplotypes, 'n_var': hm.num_variants,
        'window_start': df_div['start'].to_numpy(),
        'pi': df_div['pi'].to_numpy(),
        'theta_w': df_div['theta_w'].to_numpy(),
        'tajimas_d': df_div['tajimas_d'].to_numpy(),
        'normalized_fay_wu_h': df_neut['normalized_fay_wu_h'].to_numpy(),
        'zeng_e': df_neut['zeng_e'].to_numpy(),
        'fst': df_div2['fst'].to_numpy(),
        'dxy': df_div2['dxy'].to_numpy(),
        'h12_center': h12_centers,
        'h12': host(h12),
        'sfs_west': host(sfs_west),
        'sfs_east': host(sfs_east),
        'jsfs': host(jsfs),
    }
    return data, pd.DataFrame(timings)


def make_figure(data, timing_df):
    """Draw the genome scan: eight scan panels, two SFS, joint SFS, timing."""
    pos_mb = data['window_start'] / 1e6
    n_rows = 8
    sns.set_theme(style="darkgrid", context="paper", font_scale=0.9)
    fig = plt.figure(figsize=(18, 20))
    gs = GridSpec(n_rows, 2, figure=fig, hspace=0.35, wspace=0.25,
                  width_ratios=[3, 1],
                  left=0.06, right=0.96, top=0.95, bottom=0.04)

    smooth = 5  # overlapping windows averaged in the smoothed trace
    scan_axes = []

    def scan_panel(row, x, y, title, ylabel, color, hline=None):
        ax = fig.add_subplot(gs[row, 0])
        ax.plot(x, y, color=color, alpha=0.15, linewidth=0.4)
        # A centred moving mean over the windows that have a value. A NaN
        # window is skipped, not read as 0, which would pull the line toward
        # 0; with fewer than 3 values in reach the line has a gap.
        y_smooth = pd.Series(y).rolling(smooth, center=True, min_periods=3).mean().to_numpy()
        ax.plot(x, y_smooth, color=color, alpha=0.9, linewidth=0.8)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(title, fontsize=10, fontweight='bold', loc='left', pad=2)
        ax.tick_params(labelsize=7)
        ax.set_xlim(pos_mb[0], pos_mb[-1])
        if hline is not None:
            ax.axhline(hline, color='0.5', linewidth=0.5, linestyle='--')
        if row < n_rows - 1:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel(f'{CHROM} position (Mb)', fontsize=9)
        scan_axes.append(ax)

    scan_panel(0, pos_mb, data['pi'], 'Nucleotide diversity (West Africa)',
               r'$\pi$', '#2980b9')
    scan_panel(1, pos_mb, data['theta_w'], "Watterson's theta (West Africa)",
               r'$\theta_W$', '#27ae60')
    scan_panel(2, pos_mb, data['tajimas_d'], "Tajima's D (West Africa)", 'D',
               '#8e44ad', hline=0)
    scan_panel(3, pos_mb, data['normalized_fay_wu_h'],
               "Fay & Wu's H* (West Africa)", 'H*', '#d35400', hline=0)
    scan_panel(4, pos_mb, data['zeng_e'], "Zeng's E (West Africa)", 'E',
               '#2c3e50', hline=0)
    scan_panel(5, pos_mb, data['fst'], r'Hudson $F_{ST}$ (West vs East Africa)',
               r'$F_{ST}$', '#c0392b')
    scan_panel(6, pos_mb, data['dxy'], r'$d_{XY}$ (West vs East Africa)',
               r'$d_{XY}$', '#16a085')
    scan_panel(7, data['h12_center'] / 1e6, data['h12'],
               f"Garud's H12 (West Africa, {H12_WINDOW_SNPS:,}-SNP windows)",
               'H12', '#e67e22')

    for ax in scan_axes:
        ax.axvspan(GSTE_START_MB, GSTE_END_MB, alpha=0.15, color='#e74c3c', zorder=0)
    scan_axes[0].text((GSTE_START_MB + GSTE_END_MB) / 2, scan_axes[0].get_ylim()[1],
                      'Gste', ha='center', va='bottom', fontsize=7,
                      fontstyle='italic', color='#c0392b')

    def sfs_panel(rows, counts, title, color):
        ax = fig.add_subplot(gs[rows, 1])
        segregating = counts[1:-1]
        n_show = min(40, len(segregating))
        ax.bar(range(1, n_show + 1), segregating[:n_show], color=color,
               edgecolor='none', width=0.8)
        ax.set_xlabel('Derived allele count', fontsize=7)
        ax.set_ylabel('Count', fontsize=7)
        ax.set_title(title, fontsize=9, fontweight='bold', pad=4)
        ax.tick_params(labelsize=6)

    sfs_panel(slice(0, 2), data['sfs_west'], 'SFS (West Africa)', '#2980b9')
    sfs_panel(slice(2, 4), data['sfs_east'], 'SFS (East Africa)', '#27ae60')

    ax_jsfs = fig.add_subplot(gs[4:6, 1])
    jsfs_plot = np.log10(np.maximum(data['jsfs'], 1))
    n1 = min(40, jsfs_plot.shape[0])
    n2 = min(40, jsfs_plot.shape[1])
    im = ax_jsfs.imshow(jsfs_plot[:n1, :n2].T, origin='lower', aspect='equal',
                        cmap='viridis', interpolation='nearest')
    ax_jsfs.set_xlabel('West Africa DAC', fontsize=8)
    ax_jsfs.set_ylabel('East Africa DAC', fontsize=8)
    ax_jsfs.set_title('Joint SFS (log10)', fontsize=10, fontweight='bold', pad=6)
    ax_jsfs.tick_params(labelsize=7)
    cb = plt.colorbar(im, ax=ax_jsfs, fraction=0.046, pad=0.04, shrink=0.8)
    cb.ax.tick_params(labelsize=6)

    ax_time = fig.add_subplot(gs[6:8, 1])
    compute_rows = timing_df[~timing_df['step'].isin(
        ['load_data', 'gpu_transfer', 'TOTAL_COMPUTE', 'TOTAL_WITH_IO'])]
    label_map = {
        'diversity (pi, theta_w, tajimas_d, theta_h, theta_l)': 'diversity (5 stats)',
        'neutrality tests (fay_wu_h, normalized_fay_wu_h, zeng_e)': 'neutrality (3 tests)',
        'divergence (fst, fst_wc, dxy, da)': 'divergence (4 stats)',
        'garud_h (h1, h12, h123, h2h1)': 'Garud H (4 stats)',
    }
    names = [label_map.get(s, s) for s in compute_rows['step'].values]
    times = compute_rows['time_s'].values
    total = timing_df.loc[timing_df['step'] == 'TOTAL_COMPUTE', 'time_s'].values[0]
    colors_bar = plt.cm.Set2(np.linspace(0, 1, len(names)))
    ax_time.barh(range(len(names)), times, color=colors_bar,
                 edgecolor='0.3', linewidth=0.5)
    ax_time.set_yticks(range(len(names)))
    ax_time.set_yticklabels(names, fontsize=7)
    ax_time.set_xscale('log')
    ax_time.set_xlabel('Time (seconds)', fontsize=8)
    ax_time.set_title(f'Compute time ({total:.1f}s total)', fontsize=10,
                      fontweight='bold', pad=6)
    ax_time.tick_params(labelsize=7)
    ax_time.invert_yaxis()

    fig.suptitle(f"Ag1000G {CHROM} genome scan\n"
                 f"{int(data['n_hap'])} haplotypes, {int(data['n_var']):,} variants, "
                 f"{WINDOW_SIZE // 1000}kb windows, {STEP_SIZE // 1000}kb step",
                 fontsize=11, fontweight='bold')

    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT_DIR_FIG}/ag1000g_genome_scan.{ext}",
                    bbox_inches='tight', dpi=150)
    print(f"Figure saved to {OUT_DIR_FIG}/ag1000g_genome_scan.pdf and .png")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--figure-only", action="store_true",
                      help="compute and draw, but keep the committed timing table")
    mode.add_argument("--replot", action="store_true",
                      help="draw from the saved plot data, with no GPU work")
    args = parser.parse_args()

    if args.replot:
        data = dict(np.load(PLOT_DATA))
        timing_df = pd.read_csv(TIMING_CSV)
    else:
        hm, t_load = load_data()
        data, timing_df = compute(hm, t_load)
        np.savez_compressed(PLOT_DATA, **data)
        print(f"Plot data saved to {PLOT_DATA}")
        if args.figure_only:
            timing_df = pd.read_csv(TIMING_CSV)
            print(f"Timing panel from the committed {TIMING_CSV}")
        else:
            timing_df.to_csv(TIMING_CSV, index=False)

    print("\nGenerating figure...", flush=True)
    make_figure(data, timing_df)


if __name__ == "__main__":
    main()
