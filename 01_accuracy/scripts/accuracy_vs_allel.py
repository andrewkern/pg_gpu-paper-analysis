#!/usr/bin/env python
"""
Compare pg_gpu vs scikit-allel numerical accuracy on Ag1000G 3L.

Based on the validated comparison in debug/bench_3L_validate.py.

Produces:
  - tables/accuracy_vs_allel.csv
  - figures/accuracy_vs_allel.pdf
"""

import os
import time
import numpy as np
import pandas as pd
import allel
import zarr
import cupy as cp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from pg_gpu import (
    HaplotypeMatrix, diversity, divergence, selection, sfs, admixture,
    windowed_analysis,
)
from pg_gpu.zarr_io import read_genotypes

OUT_DIR_FIG = "01_accuracy/figures"
OUT_DIR_TBL = "01_accuracy/tables"

# Ag1000G Ag3.0 data root; AG1000G_ROOT points elsewhere on another host.
AG3 = os.environ.get("AG1000G_ROOT", "/sietch_colab/data_share/Ag1000G/Ag3.0")
ZARR_PATH = os.path.join(AG3, "ag1000g.unphased.3L.zarr")
REGION = "3L:1000000-5000000"
N_DIP = 100


def load():
    print(f"Loading {REGION}...", flush=True)
    t0 = time.time()
    hm = HaplotypeMatrix.from_zarr(ZARR_PATH, region=REGION)
    n_s = hm.num_haplotypes // 2

    # from_zarr stores diploid i as haplotype rows 2i and 2i + 1, the same
    # pairing scikit-allel's GenotypeArray.to_haplotypes() uses.
    def dip_to_hap(dip_indices):
        return [2 * i + k for i in dip_indices for k in (0, 1)]

    hm.sample_sets = {
        "pop1": dip_to_hap(range(0, N_DIP)),
        "pop2": dip_to_hap(range(N_DIP, 2 * N_DIP)),
    }

    data = read_genotypes(ZARR_PATH, region=REGION)
    gt, positions = data['gt'], data['positions']

    hm.transfer_to_gpu()
    cp.cuda.Stream.null.synchronize()

    pct_missing = 100 * np.sum(hm.haplotypes < 0) / hm.haplotypes.size
    print(f"  {hm.num_haplotypes} haps x {hm.num_variants:,} variants "
          f"({pct_missing:.1f}% missing, {time.time()-t0:.0f}s)")
    return hm, gt, positions, n_s


def main():
    hm, gt, positions, n_samples = load()

    # One site set for both libraries: sites whose two present alleles are
    # coded 0 and 1. pg_gpu's restrict_to_biallelic would also keep a site
    # with two present alleles coded otherwise (e.g. 0 and 2), which
    # scikit-allel's two-column allele counts cannot represent.
    print("Filtering to biallelic sites...", flush=True)
    is_bi = allel.GenotypeArray(gt).count_alleles().is_biallelic_01()
    hm = hm.filter(variants=is_bi, drop_all_missing=False)
    hm.transfer_to_gpu()
    cp.cuda.Stream.null.synchronize()
    print(f"  {hm.num_variants:,} biallelic variants")

    pop1_dip = list(range(N_DIP))
    pop2_dip = list(range(N_DIP, 2 * N_DIP))

    # Build allel objects from the same biallelic sites
    print("Building allel objects...", flush=True)
    g_full = allel.GenotypeArray(gt)
    g = g_full.compress(is_bi, axis=0)
    positions = positions[is_bi]
    assert np.array_equal(cp.asnumpy(cp.asarray(hm.positions)), positions)
    pos_allel = allel.SortedIndex(positions)
    ac1 = g.count_alleles(subpop=pop1_dip)
    ac2 = g.count_alleles(subpop=pop2_dip)
    del g_full

    # Haplotype subsets for selection scans
    h_allel = g.to_haplotypes()
    pop1_hap = []
    for i in range(N_DIP):
        pop1_hap.extend([2*i, 2*i+1])
    h1_allel = h_allel.subset(sel1=pop1_hap)
    del h_allel

    # Per-base statistics use one denominator on both sides: the bases from
    # the first to the last variant, inclusive, which scikit-allel's
    # watterson_theta and sequence_divergence use. pg_gpu's own default
    # (accessible span rescaled for missing calls) is a different choice,
    # so it reports raw sums here and is divided by the same count.
    n_bases = int(positions[-1] - positions[0] + 1)
    rows = []

    def add_scalar(name, pg_val, al_val):
        pg_val, al_val = float(pg_val), float(al_val)
        if np.isnan(pg_val) and np.isnan(al_val):
            rows.append({"statistic": name, "pg_gpu": pg_val, "allel": al_val,
                         "abs_error": 0.0, "rel_error": 0.0, "match": "Y"})
            return
        abs_err = abs(pg_val - al_val)
        rel_err = abs_err / max(abs(al_val), 1e-15)
        match = "Y" if rel_err < 0.01 else "~" if rel_err < 0.15 else "N"
        rows.append({"statistic": name, "pg_gpu": pg_val, "allel": al_val,
                     "abs_error": abs_err, "rel_error": rel_err, "match": match})
        print(f"  {name:<30s} pg={pg_val:.6g}  al={al_val:.6g}  rel_err={rel_err:.2e}  {match}")

    def add_array(name, pg_arr, al_arr):
        mask = np.isfinite(pg_arr) & np.isfinite(al_arr) & (np.abs(al_arr) > 1e-12)
        n = int(np.sum(mask))
        if n == 0:
            rows.append({"statistic": name, "pg_gpu": np.nan, "allel": np.nan,
                         "abs_error": np.nan, "rel_error": np.nan, "match": "N"})
            return
        corr = float(np.corrcoef(pg_arr[mask], al_arr[mask])[0, 1]) if n > 1 else 1.0
        rel_err = float(np.median(np.abs(pg_arr[mask] - al_arr[mask]) / np.abs(al_arr[mask])))
        match = "Y" if corr > 0.999 else "~" if corr > 0.99 else "N"
        rows.append({"statistic": name, "pg_gpu": np.nan, "allel": np.nan,
                     "abs_error": np.nan, "rel_error": rel_err,
                     "match": match, "correlation": corr, "n_compared": n})
        print(f"  {name:<30s} corr={corr:.6f}  med_rel_err={rel_err:.2e}  n={n}  {match}")

    # Sites with a call for every pop1 haplotype.
    complete = cp.asnumpy(cp.asarray((hm.haplotypes[hm.sample_sets["pop1"]] >= 0).all(axis=0)))

    # --- Diversity ---
    print("\nDiversity:", flush=True)
    add_scalar("pi",
               diversity.pi(hm, population="pop1", span_normalize=False) / n_bases,
               np.nansum(allel.mean_pairwise_difference(ac1)) / n_bases)
    add_scalar("theta_w",
               diversity.theta_w(hm, population="pop1", span_normalize=False) / n_bases,
               allel.watterson_theta(pos_allel, ac1))
    add_scalar("tajimas_d",
               diversity.tajimas_d(hm, population="pop1"),
               allel.tajima_d(ac1))

    # theta_W and Tajima's D differ above only through missing data: pg_gpu
    # uses each site's own number of called haplotypes in the harmonic sums,
    # and scikit-allel does not. On complete sites the two definitions agree.
    hm_c = hm.filter(variants=complete, drop_all_missing=False)
    hm_c.sample_sets = {"pop1": hm.sample_sets["pop1"]}
    ac1_c = ac1.compress(complete, axis=0)
    pos_c = positions[complete]
    n_bases_c = int(pos_c[-1] - pos_c[0] + 1)
    add_scalar("theta_w (complete sites)",
               diversity.theta_w(hm_c, population="pop1", span_normalize=False) / n_bases_c,
               allel.watterson_theta(allel.SortedIndex(pos_c), ac1_c))
    add_scalar("tajimas_d (complete sites)",
               diversity.tajimas_d(hm_c, population="pop1"),
               allel.tajima_d(ac1_c))

    # --- Divergence ---
    print("\nDivergence:", flush=True)
    num, den = allel.hudson_fst(ac1, ac2)
    add_scalar("fst_hudson",
               divergence.fst_hudson(hm, "pop1", "pop2"),
               np.nansum(num) / np.nansum(den))

    a, b, c = allel.weir_cockerham_fst(g, [pop1_dip, pop2_dip])
    add_scalar("fst_wc",
               divergence.fst_weir_cockerham(hm, "pop1", "pop2"),
               np.nansum(a) / np.nansum(a + b + c))

    add_scalar("dxy",
               divergence.dxy(hm, "pop1", "pop2", span_normalize=False) / n_bases,
               allel.sequence_divergence(positions, ac1, ac2,
                                         start=int(positions[0]),
                                         stop=int(positions[-1])))

    # --- SFS ---
    print("\nSFS:", flush=True)
    pg_sfs = sfs.sfs(hm, population="pop1").astype(float)
    al_sfs = allel.sfs(ac1[:, 1]).astype(float)
    # pg_gpu leaves the fixed classes (count 0 and n) empty; scikit-allel
    # counts sites that vary elsewhere but not in pop1 there. Compare the
    # segregating classes.
    add_array("sfs", pg_sfs[1:-1], al_sfs[1:-1])

    # The same rule in two dimensions: the corners where both populations
    # are fixed are left out.
    pg_jsfs = sfs.joint_sfs(hm, pop1="pop1", pop2="pop2").astype(float)
    al_jsfs = allel.joint_sfs(ac1[:, 1], ac2[:, 1]).astype(float)
    corner = np.zeros(pg_jsfs.shape, dtype=bool)
    corner[0, 0] = corner[-1, -1] = True
    add_array("joint_sfs", pg_jsfs[~corner], al_jsfs[~corner])

    # --- Admixture (already biallelic) ---
    print("\nAdmixture:", flush=True)
    pg_f2 = admixture.patterson_f2(hm, "pop1", "pop2")
    al_f2 = allel.patterson_f2(ac1, ac2)
    add_scalar("patterson_f2 (mean)",
               np.nanmean(pg_f2),
               np.nanmean(al_f2))

    # --- Selection ---
    print("\nSelection:", flush=True)
    # Garud's H on the complete sites: scikit-allel treats a missing call as
    # one more allele, while pg_gpu infers it by EM from the complete
    # haplotypes; on complete sites the two definitions agree.
    pg_h = selection.garud_h(hm, population="pop1", missing_data="exclude")
    al_h = allel.garud_h(h1_allel.compress(complete, axis=0))
    add_scalar("garud_h1", pg_h[0], al_h[0])
    add_scalar("garud_h12", pg_h[1], al_h[1])

    # --- Windowed (population-subsetted for fair comparison) ---
    print("\nWindowed:", flush=True)
    pg_w = windowed_analysis(hm, window_size=50_000,
                             statistics=["pi", "theta_w", "tajimas_d"],
                             populations=["pop1"], span_normalize=False)
    # scikit-allel gets pg_gpu's own windows, so both compute the same
    # windows whatever grid each library would lay by itself. pg_gpu's are
    # half-open [start, end); scikit-allel's are inclusive [start, stop].
    windows = np.column_stack([pg_w["start"].to_numpy(), pg_w["end"].to_numpy() - 1])
    al_pi, _, al_nb, _ = allel.windowed_diversity(pos_allel, ac1, windows=windows)
    al_tw = allel.windowed_watterson_theta(pos_allel, ac1, windows=windows)[0]
    add_array("windowed_pi", pg_w["pi"].values / al_nb, al_pi)
    add_array("windowed_theta_w", pg_w["theta_w"].values / al_nb, al_tw)

    pg_fst = windowed_analysis(hm, window_size=50_000,
                               statistics=["fst", "dxy"],
                               populations=["pop1", "pop2"])
    assert (pg_fst["start"].to_numpy() == pg_w["start"].to_numpy()).all()
    al_fst = allel.windowed_hudson_fst(pos_allel, ac1, ac2, windows=windows)[0]
    add_array("windowed_fst", pg_fst["fst"].values, al_fst)

    # --- Save ---
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT_DIR_TBL}/accuracy_vs_allel.csv", index=False)
    print(f"\nSaved to {OUT_DIR_TBL}/accuracy_vs_allel.csv")

    n_match = sum(1 for r in rows if r.get('match') == 'Y')
    n_close = sum(1 for r in rows if r.get('match') == '~')
    n_total = len(rows)
    print(f"Results: {n_match} exact, {n_close} close, "
          f"{n_total - n_match - n_close} mismatch out of {n_total}")

    # --- Figure ---
    scalar_rows = [r for r in rows if np.isfinite(r.get('rel_error', np.nan))
                   and r['rel_error'] > 0]
    if scalar_rows:
        sns.set_theme(style="ticks", context="paper", font_scale=1.3)
        fig, ax = plt.subplots(figsize=(7.2, 0.4 * len(scalar_rows) + 1.2))
        names = [r['statistic'] for r in scalar_rows]
        errs = [r['rel_error'] for r in scalar_rows]
        # Match status is ordered, so it is not coded by hue alone: a match
        # is a mid-gray bar, an approximate match a lighter orange one and
        # a mismatch a black one, and the last two also carry a word at
        # their end. None of these is a tool colour.
        status = {"Y": ("#666666", ""), "~": ("#E69F00", "approximate"),
                  "N": ("#000000", "mismatch")}
        ax.barh(range(len(names)), errs, height=0.7, linewidth=0,
                color=[status[r['match']][0] for r in scalar_rows])
        for i, (r, e) in enumerate(zip(scalar_rows, errs)):
            if status[r['match']][1]:
                ax.annotate(status[r['match']][1], xy=(e, i), xytext=(4, 0),
                            textcoords='offset points', va='center',
                            color='#1a1a1a')
        ax.set_xscale('log')
        ax.set_xlabel('Relative error vs scikit-allel')
        ax.set_title('pg_gpu numerical accuracy on Ag1000G 3L', loc='left')
        ax.axvline(0.01, color='0.4', linestyle=':', linewidth=1)
        ax.annotate('1%', xy=(0.01, 1), xycoords=('data', 'axes fraction'),
                    xytext=(0, 3), textcoords='offset points', ha='center',
                    va='bottom', color='#1a1a1a')
        # Offsetting a spine resets its tick labels, so despine before they
        # are set.
        sns.despine(ax=ax, offset=4)
        ax.spines['left'].set_visible(False)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names)
        ax.tick_params(axis='y', length=0)
        ax.set_ylim(len(names) - 0.5, -0.5)
        fig.tight_layout()
        fig.savefig(f"{OUT_DIR_FIG}/accuracy_vs_allel.pdf", bbox_inches='tight')
        print(f"Figure saved to {OUT_DIR_FIG}/accuracy_vs_allel.pdf")


if __name__ == "__main__":
    main()
