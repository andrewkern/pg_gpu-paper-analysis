#!/usr/bin/env python
"""
Genetic relationship matrix at biobank sample size: pg_gpu streaming a
VCZ store against PLINK2 reading a .pgen, each timed from its file to the
finished matrix.

Simulates two populations with msprime (by default 50,000 diploids over
100 Mb), keeps the sites whose alleles are exactly 0 and 1 with a minor
allele frequency of at least 0.01, and writes those same sites once as a
VCZ store and once as a PLINK2 .pgen. PLINK2's relationship matrix
assumes no very rare variants, and pg_gpu's grm has no frequency filter,
so the filter is in the data and both tools read identical sites.

pg_gpu opens the store with streaming='always' and computes the GRM chunk
by chunk on the GPU; PLINK2 runs --make-rel with its default thread
count. Each tool runs once untimed and once timed, so the input files are
in the page cache for both. The two matrices are then compared.

Produces:
  - tables/grm_vs_plink.csv

The simulated data and both tools' inputs go to a scratch directory
(GRM_SCRATCH, by default 02_performance/data/grm_vs_plink), which is not
part of the repository.

Usage (GPU and PLINK2 needed; for the paper, on a host that runs no
other job):
    python 02_performance/scripts/grm_vs_plink.py
    python 02_performance/scripts/grm_vs_plink.py --n-diploids 2000 --seq-len 5e6   # small test
"""

import argparse
import os
import subprocess
import time

import numpy as np
import pandas as pd

OUT_DIR_TBL = "02_performance/tables"
TABLE = f"{OUT_DIR_TBL}/grm_vs_plink.csv"
SCRATCH = os.environ.get("GRM_SCRATCH", "02_performance/data/grm_vs_plink")
PLINK2 = os.path.expanduser("~/bin/plink2")
MIN_MAF = 0.01
SEED = 42


def simulate(n_diploids, seq_len):
    """Two populations of n_diploids / 2 each, split 1,000 generations ago."""
    import msprime
    demography = msprime.Demography()
    for name in ("pop1", "pop2", "anc"):
        demography.add_population(name=name, initial_size=10_000)
    demography.add_population_split(time=1000, derived=["pop1", "pop2"],
                                    ancestral="anc")
    ts = msprime.sim_ancestry(
        samples={"pop1": n_diploids // 2, "pop2": n_diploids // 2},
        sequence_length=seq_len, recombination_rate=1e-8,
        demography=demography, random_seed=SEED, ploidy=2)
    return msprime.sim_mutations(ts, rate=1e-8, random_seed=SEED)


def common_biallelic_genotypes(ts):
    """Phased genotypes, shape (sites, diploids, 2), int8, and positions,
    of the sites whose alleles are exactly 0 and 1 with MAF >= MIN_MAF."""
    n_hap = ts.num_samples
    kept, positions = [], []
    for var in ts.variants(copy=False):
        g = var.genotypes
        if g.max() != 1 or g.min() != 0:
            continue
        freq = g.sum() / n_hap
        if min(freq, 1 - freq) >= MIN_MAF:
            kept.append(g.astype(np.int8))
            positions.append(int(var.site.position))
    gt = np.stack(kept).reshape(len(kept), n_hap // 2, 2)
    # Two sites can round to one integer position; VCZ and PLINK2 both take
    # the positions as given, and the GRM does not use them.
    return gt, np.asarray(positions, dtype=np.int64)


def write_plink_bed(prefix, gt, positions):
    """Write the genotypes as a PLINK .bed/.bim/.fam: 2 bits per genotype,
    variant-major, with the ALT allele as A1."""
    n_var, n_ind, _ = gt.shape
    # .bed codes: 00 homozygous A1, 10 heterozygous, 11 homozygous A2, in
    # the low-to-high bit order PLINK reads. With A1 = ALT, an ALT dosage
    # of 2, 1, 0 is the code 0, 2, 3.
    code_of_dosage = np.array([3, 2, 0], dtype=np.uint8)
    pad = (-n_ind) % 4
    with open(prefix + ".bed", "wb") as f:
        f.write(bytes([0x6C, 0x1B, 0x01]))
        for start in range(0, n_var, 2000):
            codes = code_of_dosage[gt[start:start + 2000].sum(axis=2)]
            codes = np.pad(codes, ((0, 0), (0, pad))).reshape(len(codes), -1, 4)
            packed = (codes[..., 0] | (codes[..., 1] << 2)
                      | (codes[..., 2] << 4) | (codes[..., 3] << 6))
            f.write(packed.astype(np.uint8).tobytes())
    with open(prefix + ".bim", "w") as f:
        f.writelines(f"1\tsnp{j}\t0\t{int(p)}\tT\tA\n" for j, p in enumerate(positions))
    with open(prefix + ".fam", "w") as f:
        f.writelines(f"0\tind{i}\t0\t0\t0\t-9\n" for i in range(n_ind))


def prepare(n_diploids, seq_len):
    """Simulate and write both tools' inputs, unless they are there already.
    Returns the VCZ path, the .pgen prefix, and the data's dimensions."""
    from pg_gpu.zarr_io import write_vcz

    tag = f"n{n_diploids}_L{int(seq_len)}"
    vcz_path = os.path.join(SCRATCH, f"{tag}.vcz")
    prefix = os.path.join(SCRATCH, tag)
    dims_path = prefix + ".dims.txt"
    if not (os.path.exists(dims_path) and os.path.exists(prefix + ".pgen")):
        os.makedirs(SCRATCH, exist_ok=True)
        print(f"Simulating {n_diploids:,} diploids over {seq_len / 1e6:g} Mb ...", flush=True)
        ts = simulate(n_diploids, seq_len)
        print(f"  {ts.num_sites:,} sites; keeping biallelic sites with MAF >= {MIN_MAF}",
              flush=True)
        gt, positions = common_biallelic_genotypes(ts)
        print(f"  {gt.shape[0]:,} sites kept; writing VCZ and .pgen", flush=True)
        write_vcz(vcz_path, gt, positions, contig_name="1", phased=True,
                  samples=[f"ind{i}" for i in range(gt.shape[1])])
        write_plink_bed(prefix + "_bed", gt, positions)
        subprocess.run([PLINK2, "--bfile", prefix + "_bed", "--make-pgen",
                        "--out", prefix], capture_output=True, check=True)
        with open(dims_path, "w") as f:
            f.write(f"{gt.shape[1]} {gt.shape[0]}\n")
    with open(dims_path) as f:
        n_ind, n_var = (int(x) for x in f.read().split())
    return vcz_path, prefix, n_ind, n_var


def pg_gpu_grm(vcz_path):
    import cupy as cp
    from pg_gpu import GenotypeMatrix, relatedness
    gm = GenotypeMatrix.from_zarr(vcz_path, streaming="always")
    grm = relatedness.grm(gm)
    cp.cuda.Stream.null.synchronize()
    return np.asarray(grm)


def plink_grm_command(prefix):
    # 'triangle bin' writes the lower triangle, diagonal included, as
    # float64 in row order.
    return [PLINK2, "--pfile", prefix, "--make-rel", "triangle", "bin",
            "--out", prefix + "_rel"]


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return time.perf_counter() - t0, out


def largest_difference(grm, plink_rel_path):
    """Largest absolute difference between pg_gpu's matrix and PLINK2's
    lower triangle, read one block of rows at a time."""
    n = grm.shape[0]
    tri = np.memmap(plink_rel_path, dtype=np.float64, mode="r")
    assert tri.size == n * (n + 1) // 2, (tri.size, n)
    worst, offset = 0.0, 0
    for i in range(n):
        row = tri[offset:offset + i + 1]
        worst = max(worst, float(np.max(np.abs(row - grm[i, :i + 1]))))
        offset += i + 1
    return worst


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--n-diploids", type=int, default=50_000)
    parser.add_argument("--seq-len", type=float, default=1e8)
    args = parser.parse_args()

    vcz_path, prefix, n_ind, n_var = prepare(args.n_diploids, args.seq_len)
    print(f"{n_ind:,} diploids x {n_var:,} sites", flush=True)
    plink_cmd = plink_grm_command(prefix)
    run_plink = lambda: subprocess.run(plink_cmd, capture_output=True, check=True)

    # One untimed run of each, then one timed run of each.
    t_pg_first, _ = timed(lambda: pg_gpu_grm(vcz_path))
    t_plink_first, _ = timed(run_plink)
    t_pg, grm = timed(lambda: pg_gpu_grm(vcz_path))
    t_plink, _ = timed(run_plink)
    print(f"  pg_gpu (streamed VCZ): {t_pg:8.1f} s  (first run {t_pg_first:.1f} s)")
    print(f"  PLINK2 (.pgen):        {t_plink:8.1f} s  (first run {t_plink_first:.1f} s)")

    worst = largest_difference(grm, prefix + "_rel.rel.bin")
    print(f"  largest absolute difference between the matrices: {worst:.2e}")

    os.makedirs(OUT_DIR_TBL, exist_ok=True)
    pd.DataFrame([{
        "n_diploids": n_ind, "n_sites": n_var, "min_maf": MIN_MAF,
        "pg_gpu_s": t_pg, "plink_s": t_plink,
        "pg_gpu_first_run_s": t_pg_first, "plink_first_run_s": t_plink_first,
        "plink_threads": os.cpu_count(), "max_abs_diff": worst,
    }]).to_csv(TABLE, index=False)
    print(f"Saved to {TABLE}")


if __name__ == "__main__":
    main()
