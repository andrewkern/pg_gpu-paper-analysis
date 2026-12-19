#!/usr/bin/env python
"""
The Ag1000G 3R genome-scan workflow (Figure 2) in scikit-allel, timed.

Times scikit-allel's own functions for the statistics that
ag1000g_workflow.py computes with pg_gpu, on the same data: the phased
3R store, the same West and East Africa samples, the same accessibility
mask, and the same 100 kb windows with a 10 kb step (Garud's H on
1,000-SNP windows with a 200-SNP step). Runs on the CPU only.

scikit-allel has no function for theta_H, theta_L, Fay and Wu's H,
Zeng's E, or d_a; these are listed as not covered in the table instead
of being timed. scikit-allel works on the 200 diploids of the two
populations only, while pg_gpu loads all 1,470; this favours
scikit-allel.

Produces:
  - tables/ag1000g_workflow_allel_timing.csv
"""

import json
import os
import time

import allel
import numpy as np
import pandas as pd
import zarr

OUT_DIR_TBL = "05_application/tables"
OUT_CSV = f"{OUT_DIR_TBL}/ag1000g_workflow_allel_timing.csv"

# Ag1000G Ag3.0 data root; AG1000G_ROOT points elsewhere on another host.
AG3 = os.environ.get("AG1000G_ROOT", "/sietch_colab/data_share/Ag1000G/Ag3.0")
ZARR_PATH = os.path.join(AG3, "vcf/phased_vcf/AgamP3.phased.zarr")
MASK_NPZ = os.path.join(AG3, "args_trees/singer/agp3.is_accessible.txt.npz")
CHROM = "3R"
WINDOW_SIZE = 100_000
STEP_SIZE = 10_000
H12_WINDOW_SNPS = 1000
H12_STEP_SNPS = 200

NOT_COVERED = ["theta_h", "theta_l", "fay_wu_h", "normalized_fay_wu_h",
               "zeng_e", "da"]


def main():
    timings = []

    def timed(step, fn):
        t0 = time.perf_counter()
        out = fn()
        dt = time.perf_counter() - t0
        timings.append({"step": step, "time_s": dt})
        print(f"  {step}: {dt:.1f}s", flush=True)
        return out

    print(f"Loading {CHROM}...", flush=True)
    t0 = time.perf_counter()
    store = zarr.open_group(ZARR_PATH, mode='r')
    grp = store[CHROM]
    pos_all = np.array(grp['variants/POS'])
    n_samp = grp['calldata/GT'].shape[1]

    # population_assignments.json indexes haplotypes as [allele 0 | allele 1]
    # of every diploid; diploid i is haplotype i.
    with open(f"{OUT_DIR_TBL}/population_assignments.json") as f:
        pops = json.load(f)
    west = sorted(h for h in pops["west_africa"] if h < n_samp)
    east = sorted(h for h in pops["east_africa"] if h < n_samp)
    dips = west + east

    # Same accessibility rule as the pg_gpu workflow: keep the variants at
    # accessible positions, and divide per-base statistics by accessible
    # bases. mask[i] is position i + 1.
    is_acc = np.load(MASK_NPZ)[f"access_{CHROM}"].astype(bool)
    keep = is_acc[pos_all - 1]
    pos = pos_all[keep]
    gt = np.asarray(grp['calldata/GT'].oindex[np.flatnonzero(keep), dips, :])
    g = allel.GenotypeArray(gt)
    del gt
    t_load = time.perf_counter() - t0
    timings.append({"step": "load_data", "time_s": t_load})
    print(f"  {len(dips)} diploids x {len(pos):,} accessible variants ({t_load:.0f}s)",
          flush=True)

    sub_w = list(range(len(west)))
    sub_e = list(range(len(west), len(dips)))
    start, stop = int(pos[0]), int(pos[-1])
    win = dict(size=WINDOW_SIZE, step=STEP_SIZE, start=start, stop=stop)

    print("\nAllele counts and haplotypes:", flush=True)
    ac_w = timed("allele counts (both populations)",
                 lambda: g.count_alleles(subpop=sub_w))
    ac_e = g.count_alleles(subpop=sub_e)
    h_w = timed("haplotypes (West Africa)",
                lambda: g.subset(sel1=sub_w).to_haplotypes())

    print(f"\nWindowed statistics ({WINDOW_SIZE // 1000}kb windows, "
          f"{STEP_SIZE // 1000}kb step):", flush=True)
    timed("windowed pi", lambda: allel.windowed_diversity(
        pos, ac_w, is_accessible=is_acc, **win))
    timed("windowed theta_w", lambda: allel.windowed_watterson_theta(
        pos, ac_w, is_accessible=is_acc, **win))
    timed("windowed tajimas_d", lambda: allel.windowed_tajima_d(pos, ac_w, **win))
    timed("windowed hudson fst", lambda: allel.windowed_hudson_fst(
        pos, ac_w, ac_e, **win))
    timed("windowed weir-cockerham fst", lambda: allel.windowed_weir_cockerham_fst(
        pos, g, [sub_w, sub_e], **win))
    timed("windowed dxy", lambda: allel.windowed_divergence(
        pos, ac_w, ac_e, is_accessible=is_acc, **win))
    timed("garud h (1000-SNP windows)", lambda: allel.moving_garud_h(
        h_w, size=H12_WINDOW_SNPS, step=H12_STEP_SNPS))
    nsl = timed("nsl (per variant)", lambda: allel.nsl(h_w))
    timed("windowed mean nsl", lambda: allel.windowed_statistic(
        pos, nsl, statistic=np.nanmean, **win))

    print("\nSFS:", flush=True)
    timed("sfs (West Africa)", lambda: allel.sfs(ac_w[:, 1]))
    timed("joint sfs", lambda: allel.joint_sfs(ac_w[:, 1], ac_e[:, 1]))

    compute = sum(t["time_s"] for t in timings if t["step"] != "load_data")
    timings.append({"step": "TOTAL_COMPUTE", "time_s": compute})
    timings.append({"step": "TOTAL_WITH_IO", "time_s": compute + t_load})
    for stat in NOT_COVERED:
        timings.append({"step": f"not covered: {stat}", "time_s": np.nan})

    df = pd.DataFrame(timings)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nTotal compute: {compute:.0f}s ({compute / 60:.1f} min); "
          f"with load: {compute + t_load:.0f}s")
    print(f"Not covered by scikit-allel: {', '.join(NOT_COVERED)}")
    print(f"Saved {OUT_CSV}")


if __name__ == "__main__":
    main()
