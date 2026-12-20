#!/usr/bin/env python
"""
An example of demographic inference from LD statistics using pg_gpu + moments.

Mirrored from ``pg_gpu/examples/moments_integration_demo.py``. The
upstream is the canonical example; this in-repo copy keeps the paper
figure regeneration tied to this repo's commit graph.

This script simulates replicate 1Mb regions under a three population model with
recent admixture using msprime, then computes LD statistics with pg_gpu,
then fits the demographic model using the `Demes` inference engine from moments.LD.

Produces:
  - 01_accuracy/figures/moments_3pop_true_model.png
  - 01_accuracy/figures/moments_3pop_fitted_vs_observed.png
  - 01_accuracy/tables/moments_3pop_integration_demo/  (scratch: VCFs, YAMLs, fitted parameters)

The ``moments`` package is heavy (msprime + demes + demesdraw + moments.LD)
and is not in the default pg_gpu pixi environment. Run inside the
``moments`` pixi feature instead:

    pixi run -e moments --manifest-path /home/adkern/pg_gpu/pixi.toml \\
        python 01_accuracy/scripts/moments_integration_demo.py
"""

import os
import gzip
import io
import numpy as np
import matplotlib.pyplot as plt
import msprime
import demes
import demesdraw
import moments
import moments.LD
import logging
import multiprocessing
import pickle
import sys
from collections import OrderedDict
from math import ceil

import pandas as pd
import threadpoolctl
import yaml

import pg_gpu.moments_ld

logger = logging.getLogger()
logger.setLevel(logging.INFO)
formatter = logging.Formatter('[%(asctime)s] %(message)s', datefmt='%H:%M:%S')
for handler in logger.handlers:
    handler.setFormatter(formatter)


# ── Settings ───────────────────────────────────────────────────

NUM_REPS = 200
SEQ_LEN = 1_000_000
MUT_RATE = 1.5e-8
REC_RATE = 1.5e-8
SAMPLE_SIZE = 10  # diploids per population
SAMPLE_POPS = ["deme0", "deme1", "deme2"]

# Scratch directory: VCF replicates, demes YAMLs (true + fitted),
# optimization options, and the Godambe-SE summary. Lives under tables/
# because none of these are figures; the two figures land in FIG_DIR.
DATA_DIR = "01_accuracy/tables/moments_3pop_integration_demo"
TABLES_DIR = "01_accuracy/tables"
FIG_DIR = "01_accuracy/figures"
R_BINS = np.array([0, 1e-7, 5e-7, 1e-6, 5e-6, 1e-5, 5e-5, 1e-4, 5e-4])


# ── Model definition and simulation ────────────────────────────

def simulate_data(demographic_model, vcf_dir):
    """
    Simulate replicate regions with msprime and write VCFs, alongside
    samples-to-deme map and flat recombination map. Return paths to
    VCF files, recombination map, and samples file.
    """
    os.makedirs(vcf_dir, exist_ok=True)
    vcf_paths = [os.path.join(vcf_dir, f"rep_{i}.vcf.gz") for i in range(NUM_REPS)]
    map_path = os.path.join(vcf_dir, "flat_map.txt")
    samples_path = os.path.join(vcf_dir, "samples.txt")

    tree_sequences = msprime.sim_ancestry(
        {pop: SAMPLE_SIZE for pop in SAMPLE_POPS},
        demography=msprime.Demography.from_demes(demographic_model),
        sequence_length=SEQ_LEN,
        recombination_rate=REC_RATE,
        num_replicates=NUM_REPS,
        random_seed=1024,
    )
    for i, (ts, vcf) in enumerate(zip(tree_sequences, vcf_paths)):
        ts = msprime.sim_mutations(ts, rate=MUT_RATE, random_seed=i * 10 + 1)
        population_names = [pop.metadata["name"] for pop in ts.populations()]
        individual_populations = [population_names[ind.population] for ind in ts.individuals()]
        individual_names = [f"{pop}{i}" for i, pop in enumerate(individual_populations)]
        # Keep only sites with one ALT allele. moments skips every site with
        # more than one ALT allele, while pg_gpu keeps a site whose present
        # alleles are any two; one-ALT sites give both parsers the same sites.
        buf = io.StringIO()
        ts.write_vcf(buf, individual_names=individual_names, position_transform="legacy")
        with gzip.open(vcf, "wt") as out:
            out.writelines(line for line in buf.getvalue().splitlines(keepends=True)
                           if line.startswith("#") or "," not in line.split("\t", 5)[4])

    # write samples file
    with open(samples_path, "w") as handle:
        handle.write("sample\tpop\n")
        for name, pop in zip(individual_names, individual_populations):
            handle.write(f"{name}\t{pop}\n")

    # write flat recombination map
    with open(map_path, "w") as handle:
        handle.write("pos\tMap(cM)\n")
        handle.write("0\t0\n")
        handle.write(f"{SEQ_LEN}\t{REC_RATE * SEQ_LEN * 100}\n")

    return vcf_paths, map_path, samples_path


generative_model = """
# YAML of the generative model to simulate and subsequently fit.
# See the demes docs for details on the specification:
# https://popsim-consortium.github.io/demes-docs/latest/introduction.html
time_units: generations
generation_time: 1
demes:
    - name: anc
      epochs:
        - {end_time: 15000.0, start_size: 10000.0}
    - name: trunk
      ancestors: [anc]
      epochs:
        - {end_time: 5000.0, start_size: 20000.0}
    - name: deme0
      ancestors: [anc]
      epochs:
        - {end_time: 0, start_size: 5000.0, end_size: 50000.0}
    - name: deme1
      ancestors: [trunk]
      epochs:
        - {end_time: 0, start_size: 20000.0}
    - name: deme2
      ancestors: [trunk]
      epochs:
        - {end_time: 0, start_size: 20000.0}
migrations:
    - {source: deme0, dest: deme2, rate: 0.0001}
"""


moments_optimization_options = """
# YAML mapping parameters to slots in the demes model.
# See the moments.Demes documentation for more details:
# https://momentsld.github.io/moments/extensions/demes.html
parameters:
    - name: N_anc
      description: Size of ancestral population
      values:
        - demes:
            anc:
                epochs:
                    0: start_size
    - name: N_trunk
      description: Size of ancestor of deme1 and deme2
      values:
        - demes:
            trunk:
                epochs:
                    0: start_size
    - name: N_deme0_start
      description: Historical size of deme0
      values:
        - demes:
            deme0:
                epochs:
                    0: start_size
    - name: N_deme0_end
      description: Contemporary size of deme0
      values:
        - demes:
            deme0:
                epochs:
                    0: end_size
    - name: N_deme1
      description: Size of deme1
      values:
        - demes:
            deme1:
                epochs:
                    0: start_size
    - name: N_deme2
      description: Size of deme2
      values:
        - demes:
            deme2:
                epochs:
                    0: start_size
    - name: T_trunk
      description: Time ago where deme0 and trunk merge
      values:
        - demes:
            anc:
                epochs:
                    0: end_time
    - name: T_recent
      description: Time ago where deme1 and deme2 merge
      values:
        - demes:
            trunk:
                epochs:
                    0: end_time
    - name: M_deme0_deme2
      description: Migration from deme0 to deme2 forwards in time
      values:
        - migrations:
            0: rate
constraints:
    - params: [T_trunk, T_recent]
      constraint: greater_than
"""


# ── Usage ──────────────────────────────────────────────────────

# ── Parsing with moments, fitting, and the comparison ──────────

PARSE_PROCS = 48     # processes for the native moments parser (single-threaded each)
PERTURB = 0.5        # fold by which the start is perturbed away from the true model
PERTURB_SEED = 11    # seed of that perturbation; both fits use the same start
BOOTSTRAP_SEED = 5   # seed of the bootstrap resampling, the same for both parsers


def _native_one(vcf, map_path, samples_path):
    with threadpoolctl.threadpool_limits(1):
        return vcf, moments.LD.Parsing.compute_ld_statistics(
            vcf, rec_map_file=map_path, pop_file=samples_path,
            pops=SAMPLE_POPS, r_bins=R_BINS, report=False,
        )


def native_ld_statistics(vcf_paths, map_path, samples_path):
    """Parse every replicate with moments' own parser, in parallel, cached
    in DATA_DIR: at about a minute per replicate this is the slow step."""
    cache = os.path.join(DATA_DIR, "ld_stats_moments.pkl")
    if os.path.exists(cache):
        with open(cache, "rb") as handle:
            return pickle.load(handle)
    with multiprocessing.get_context("fork").Pool(PARSE_PROCS) as pool:
        parsed = dict(pool.starmap(_native_one, [(v, map_path, samples_path) for v in vcf_paths]))
    stats = {vcf: parsed[vcf] for vcf in vcf_paths}
    with open(cache, "wb") as handle:
        pickle.dump(stats, handle)
    return stats


def fit_model(ld_stats, parser, true_yaml_path, optim_options_path):
    """Bootstrap the parsed statistics, fit the model and estimate standard
    errors. Returns the bootstrap means, varcovs and statistic names, and
    the paths of the fitted model and of its parameter table."""
    # bootstrap_data, get_bootstrap_sets and the perturbation all draw from
    # numpy's global generator. Reseeding before each gives both parsers' fits
    # the same resampling and the same start, so they differ only by the
    # parsed statistics.
    np.random.seed(BOOTSTRAP_SEED)
    mv = moments.LD.Parsing.bootstrap_data(ld_stats)
    means, varcovs, stats = moments.LD.Inference.remove_normalized_data(
        mv["means"], mv["varcovs"], normalization=0,
        num_pops=len(SAMPLE_POPS), statistics=mv["stats"],
    )
    np.random.seed(BOOTSTRAP_SEED)
    bootstraps = moments.LD.Parsing.get_bootstrap_sets(ld_stats)
    suffix = "" if parser == "pg_gpu" else f"_{parser}"
    fitted_yaml_path = os.path.join(DATA_DIR, f"fitted_model{suffix}.yaml")
    summary_path = os.path.join(DATA_DIR, f"fitted_parameters{suffix}.txt")
    logger.info(f"Fitting the model to the {parser}-parsed statistics")
    np.random.seed(PERTURB_SEED)
    moments.Demes.Inference.optimize_LD(
        true_yaml_path, optim_options_path, means, varcovs,
        pop_ids=SAMPLE_POPS, perturb=PERTURB, rs=R_BINS,
        normalization=SAMPLE_POPS[0], method="powell",
        output=fitted_yaml_path, overwrite=True, verbose=True,
    )
    moments.Demes.Inference.uncerts_LD(
        fitted_yaml_path, optim_options_path, means, varcovs,
        bootstraps=bootstraps,
        statistics=stats, pop_ids=SAMPLE_POPS, rs=R_BINS,
        normalization=SAMPLE_POPS[0], method="GIM", output=summary_path,
        overwrite=True,
    )
    return means, varcovs, stats, fitted_yaml_path, summary_path


def _true_values(true_yaml_path, optim_options_path):
    """Each fitted parameter's value in the generating model, read from the
    slot that the options file maps it to."""
    with open(true_yaml_path) as handle:
        model = yaml.safe_load(handle)
    with open(optim_options_path) as handle:
        options = yaml.safe_load(handle)
    demes_by_name = {d["name"]: d for d in model["demes"]}
    truth = {}
    for param in options["parameters"]:
        slot = param["values"][0]
        if "demes" in slot:
            (deme, spec), = slot["demes"].items()
            (epoch, field), = spec["epochs"].items()
            truth[param["name"]] = demes_by_name[deme]["epochs"][epoch][field]
        else:
            (index, field), = slot["migrations"].items()
            truth[param["name"]] = model["migrations"][index][field]
    return truth


def write_comparison(fits, ld_stats, ld_stats_moments, true_yaml_path, optim_options_path):
    """One row per parameter: the true value, and each parser's estimate
    and standard error; plus the largest difference between the two
    parsers' statistics, relative to the largest value in its bin (an
    entry near zero in a bin of large values makes the element-wise ratio
    meaningless)."""
    truth = _true_values(true_yaml_path, optim_options_path)
    table = pd.DataFrame({"param": list(truth), "true_value": list(truth.values())})
    for parser, fit in fits.items():
        est = pd.read_csv(fit[4], sep="\t").rename(columns={"#param": "param"})
        table = table.merge(est.rename(columns={"opt_value": f"{parser}_estimate",
                                                "std_err": f"{parser}_std_err"}), on="param")
    table["rel_diff_estimates"] = ((table.pg_gpu_estimate - table.moments_estimate).abs()
                                   / table.moments_estimate.abs())
    path = os.path.join(TABLES_DIR, "moments_3pop_parameter_comparison.csv")
    table.to_csv(path, index=False)
    worst = 0.0
    for vcf, mom in ld_stats_moments.items():
        for g, m in zip(ld_stats[vcf]["sums"], mom["sums"]):
            g, m = np.asarray(g, float), np.asarray(m, float)
            if np.any(m):
                worst = max(worst, float(np.max(np.abs(g - m)) / np.max(np.abs(m))))
    logger.info(f"Wrote {path}; largest difference between the parsers' statistics, relative to its bin: {worst:.2e}\n"
                f"{table.to_string(index=False)}")


if __name__ == "__main__":

    logger.info(f"Scratch output will be saved to {DATA_DIR}")
    logger.info(f"Final figures will be saved to {FIG_DIR}")
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    true_yaml_path = os.path.join(DATA_DIR, "true_model.yaml")
    logger.info(f"Writing generative model to {true_yaml_path}:\n{generative_model.strip()}")
    with open(true_yaml_path, "w") as handle:
        handle.write(generative_model)

    true_model_path = os.path.join(FIG_DIR, "moments_3pop_true_model.png")
    logger.info(f"Plotting generative model at {true_model_path}")
    fig, axs = plt.subplots(1, figsize=(4, 4), constrained_layout=True)
    demesdraw.tubes(demes.load(true_yaml_path))
    plt.savefig(true_model_path)
    plt.close(fig)


    vcf_path = os.path.join(DATA_DIR, "data")
    logger.info("Simulating chunks of sequence")
    vcf_paths, map_path, samples_path = simulate_data(demes.load(true_yaml_path), vcf_path)

    # ── pg_gpu drop-in replacement ─────────────────────────────────
    #
    # pg_gpu.moments_ld.compute_ld_statistics takes the same arguments as
    # moments.LD.Parsing.compute_ld_statistics and returns the same format,
    # so bootstrapping, optimization and uncertainty estimation run unchanged
    # on either. The data are parsed with both, and the model is fitted to
    # each, from the same perturbed start.
    #
    logger.info("Calculating statistics across chunks with pg_gpu")
    ld_stats = {
        vcf: pg_gpu.moments_ld.compute_ld_statistics(
            vcf, rec_map_file=map_path, pop_file=samples_path,
            pops=SAMPLE_POPS, r_bins=R_BINS, report=False,
        ) for vcf in vcf_paths
    }
    logger.info(f"Calculating statistics across chunks with moments ({PARSE_PROCS} processes)")
    ld_stats_moments = native_ld_statistics(vcf_paths, map_path, samples_path)

    optim_options_path = os.path.join(DATA_DIR, "options.yaml")
    logger.info(f"Writing optimization options to {optim_options_path}")
    with open(optim_options_path, "w") as handle:
        handle.write(moments_optimization_options)

    fits = {parser: fit_model(stats, parser, true_yaml_path, optim_options_path)
            for parser, stats in (("pg_gpu", ld_stats), ("moments", ld_stats_moments))}
    write_comparison(fits, ld_stats, ld_stats_moments, true_yaml_path, optim_options_path)

    # The fitted-curve figure shows the pg_gpu fit.
    bootstrap_means, bootstrap_varcovs, bootstrap_stats, fitted_yaml_path, summary_path = fits["pg_gpu"]
    with open(summary_path) as handle:
        logger.info(f"Wrote estimates to {summary_path}:\n{handle.read().strip()}")


    plot_path = os.path.join(FIG_DIR, "moments_3pop_fitted_vs_observed.png")
    logger.info(f"Plotting fitted vs observed statistics at {plot_path}")
    fitted = moments.Demes.Inference.compute_bin_stats(
        demes.load(fitted_yaml_path),
        SAMPLE_POPS,
        rs=R_BINS,
    )
    fitted = moments.LD.Inference.sigmaD2(fitted)
    fitted = moments.LD.Inference.remove_normalized_lds(fitted, normalization=0)
    ld_stat_names, het_stat_names = bootstrap_stats
    cols = 4
    rows = ceil(len(ld_stat_names) / cols)
    fig = moments.LD.Plotting.plot_ld_curves_comp(
        fitted,
        bootstrap_means,
        bootstrap_varcovs,
        stats_to_plot=[[x] for x in ld_stat_names],
        statistics=bootstrap_stats,
        rs=R_BINS, binned_data=True, plot_vcs=True,
        rows=rows, cols=cols, fig_size=(cols*2.25, rows*2),
    )
    plt.savefig(plot_path)


