# Re-run the paper-analysis pipeline end-to-end. Every script writes
# into its section's sibling figures/ and tables/, both of which are
# committed to git -- a `make all` should produce a clean diff if
# nothing in the pg_gpu library has drifted.
#
# Scripts must run from the repo root (their output paths are
# hardcoded relative); make uses $(CURDIR) by default, so just invoke
# `make` from this directory.
#
# Usage
# -----
#   make help              this message
#   make all               every section in dependency order (~1.5-2.5 h)
#   make <section>         one section, e.g. `make 02_performance`
#   make <section>/<name>  one script, e.g. `make 05_application/ag1000g_lostruct`
#   make 06_full           include the multi-hour stdpopsim regenerate of chr15
#   make estimates         per-section runtime estimates
#   make provenance        record pg_gpu, CUDA and GPU versions in provenance.json
#   make clean-caches      delete cached pg_gpu results so the next run recomputes them
#
# Knobs
# -----
#   CUDA=N                 GPU index for pg_gpu (default 0)
#   PROVENANCE_OUT=path    where make provenance writes (default provenance.json)
#   PIXI_MANIFEST=path     pg_gpu's pixi.toml (default: the v0.2.0 worktree,
#                          /home/adkern/pg_gpu-v0.2.0/pixi.toml, so a run uses the
#                          released pg_gpu whatever branch ~/pg_gpu has checked out)

SHELL := /bin/bash
CUDA ?= 0
PIXI_MANIFEST ?= /home/adkern/pg_gpu-v0.2.0/pixi.toml

PIXI_PY = CUDA_VISIBLE_DEVICES=$(CUDA) pixi run --manifest-path $(PIXI_MANIFEST) python
# moments_integration_demo needs the moments feature: msprime + demes +
# demesdraw + moments.LD. pg_gpu ships this as a separate pixi env.
PIXI_MOMENTS_PY = CUDA_VISIBLE_DEVICES=$(CUDA) pixi run -e moments --manifest-path $(PIXI_MANIFEST) python
VENV_PY = .venv/bin/python

# Wrap a command with a stamped wall-time line so a `make all` log
# shows section + per-script wall in real time. Avoids a hard
# dependency on /usr/bin/time (which not every host carries).
#
# The wrapper captures $1's exit code (rc), still prints the "done in"
# timing line even on failure, then exits with rc so make sees a real
# success/failure -- previously this used ; between commands and the
# trailing echo masked python crashes as exit 0.
define timed
	@echo "[$(@F)] start"; \
	_t0=$$(date +%s); \
	$1; rc=$$?; \
	echo "[$(@F)] done in $$(( $$(date +%s) - _t0 ))s (rc=$$rc)"; \
	exit $$rc
endef

.DEFAULT_GOAL := help

# Phony declarations: every target below is a command, not a file
# (the section names happen to share names with the section
# directories, and the per-script targets use slashes; both would
# otherwise be treated as file targets and skipped if the path
# exists).
.PHONY: help all estimates provenance clean-caches \
        01_accuracy 01_accuracy/accuracy_vs_allel \
                    01_accuracy/accuracy_vs_plink \
                    01_accuracy/missing_data_bias \
                    01_accuracy/scikit_allel_comparison \
                    01_accuracy/moments_integration_demo \
                    01_accuracy/multipop_ld_benchmark_2pop \
                    01_accuracy/multipop_ld_benchmark_3pop \
                    01_accuracy/multipop_ld_benchmark_4pop \
                    01_accuracy/four_pop_ld_demo \
                    01_accuracy/moments_ld_decay_comparison \
        02_performance 02_performance/benchmark_3R \
                       02_performance/tskit_comparison \
                       02_performance/benchmark_3R_replot \
                       02_performance/benchmark_simulated \
                       02_performance/benchmark_simulated_replot \
                       02_performance/benchmark_plink_from_file \
                       02_performance/grm_vs_plink \
        03_scaling 03_scaling/scaling_samples_variants \
        05_application 05_application/build_populations \
                       05_application/ag1000g_workflow \
                       05_application/ag1000g_workflow_allel \
                       05_application/ag1000g_workflow_figure_only \
                       05_application/ag1000g_workflow_replot \
                       05_application/ag1000g_lostruct \
                       05_application/local_pca \
        06_simulated_genome_scan 06_full \
                       06_simulated_genome_scan/simulate \
                       06_simulated_genome_scan/ts_to_vcz \
                       06_simulated_genome_scan/genome_scan_ooa \
                       06_simulated_genome_scan/replot

# -----------------------------------------------------------------------
# Aggregate targets
# -----------------------------------------------------------------------

help:
	@echo "Usage:"
	@echo "  make all               rerun every section (~1.5-2.5 h)"
	@echo "  make <section>         e.g. make 02_performance"
	@echo "  make <section>/<name>  e.g. make 05_application/ag1000g_lostruct"
	@echo "  make 06_full           include the multi-hour stdpopsim simulate"
	@echo "  make estimates         show per-section wall estimates"
	@echo "  make provenance        write provenance.json (pg_gpu, CUDA, GPU)"
	@echo "  make clean-caches      delete cached pg_gpu results"
	@echo ""
	@echo "Knobs:  CUDA=N (default 0)  PIXI_MANIFEST=path"

estimates:
	@echo "Per-section estimates (caches missing, data on disk):"
	@echo "  01_accuracy                ~15-20 min"
	@echo "  02_performance             ~45-60 min  (~30 min more if 02_performance/cache/stress_test_3R_results.txt is absent)"
	@echo "  03_scaling                 ~15-25 min"
	@echo "  05_application             ~10-20 min"
	@echo "  06_simulated_genome_scan   ~16 min   (assumes chr15.vcz on disk)"
	@echo "  total                      ~1.5-2.5 h serial"
	@echo ""
	@echo "  06_full adds ~3-4 h to regenerate chr15 from stdpopsim."

all: provenance 01_accuracy 02_performance 03_scaling 05_application 06_simulated_genome_scan
	@echo "All sections completed."

# Each full run records what made its results. It uses the same pixi
# env and GPU as the scripts.
PROVENANCE_OUT ?= provenance.json

provenance:
	$(PIXI_PY) provenance.py $(PROVENANCE_OUT)

# Caches that hold pg_gpu results. A script that finds one skips the
# pg_gpu computation, so a run against a new pg_gpu must delete them
# first. The multipop_ld_benchmark cache holds only moments output and
# is kept; the 06 .npy files are rewritten by every genome_scan_ooa run.
PG_GPU_CACHES = \
	02_performance/cache/stress_test_3R_results.txt \
	02_performance/cache/ld_bench_3R.csv \
	03_scaling/tables/scaling_samples.csv \
	03_scaling/tables/scaling_variants.csv \
	01_accuracy/tables/four_pop_ld_demo_data/ld_stats_cache.pkl \
	01_accuracy/tables/moments_ld_decay_comparison_data/ld_stats_cache.pkl

clean-caches:
	rm -f $(PG_GPU_CACHES)

# -----------------------------------------------------------------------
# 01_accuracy -- pg_gpu numerical agreement with scikit-allel, PLINK,
# and moments. scikit_allel_comparison reads zarr fixtures from
# /home/adkern/pg_gpu/examples/data/; moments_integration_demo runs in
# the moments pixi feature because msprime/demes/moments aren't in the
# default env.
# -----------------------------------------------------------------------

01_accuracy: 01_accuracy/accuracy_vs_allel \
             01_accuracy/accuracy_vs_plink \
             01_accuracy/missing_data_bias \
             01_accuracy/scikit_allel_comparison \
             01_accuracy/moments_integration_demo \
             01_accuracy/multipop_ld_benchmark_2pop \
             01_accuracy/multipop_ld_benchmark_3pop \
             01_accuracy/multipop_ld_benchmark_4pop \
             01_accuracy/four_pop_ld_demo \
             01_accuracy/moments_ld_decay_comparison

01_accuracy/accuracy_vs_allel:
	$(call timed,$(PIXI_PY) 01_accuracy/scripts/accuracy_vs_allel.py)

01_accuracy/accuracy_vs_plink:
	$(call timed,$(PIXI_PY) 01_accuracy/scripts/accuracy_vs_plink.py)

01_accuracy/missing_data_bias:
	$(call timed,$(PIXI_PY) 01_accuracy/scripts/missing_data_bias.py)

01_accuracy/scikit_allel_comparison:
	$(call timed,$(PIXI_PY) 01_accuracy/scripts/scikit_allel_comparison.py)

01_accuracy/moments_integration_demo:
	$(call timed,$(PIXI_MOMENTS_PY) 01_accuracy/scripts/moments_integration_demo.py)

# multipop_ld_benchmark.py takes n_pops as a positional arg; one
# Make target per n_pops value used in the paper.
01_accuracy/multipop_ld_benchmark_2pop:
	$(call timed,$(PIXI_MOMENTS_PY) 01_accuracy/scripts/multipop_ld_benchmark.py 2)

01_accuracy/multipop_ld_benchmark_3pop:
	$(call timed,$(PIXI_MOMENTS_PY) 01_accuracy/scripts/multipop_ld_benchmark.py 3)

01_accuracy/multipop_ld_benchmark_4pop:
	$(call timed,$(PIXI_MOMENTS_PY) 01_accuracy/scripts/multipop_ld_benchmark.py 4)

01_accuracy/four_pop_ld_demo:
	$(call timed,$(PIXI_MOMENTS_PY) 01_accuracy/scripts/four_pop_ld_demo.py)

01_accuracy/moments_ld_decay_comparison:
	$(call timed,$(PIXI_MOMENTS_PY) 01_accuracy/scripts/moments_ld_decay_comparison.py)

# -----------------------------------------------------------------------
# 02_performance -- wall-clock benchmarks on the full Ag1000G 3R arm
# benchmark_3R reads 02_performance/cache/stress_test_3R_results.txt
# as a ~30 min cache; if missing, the script reruns the stress test from
# the pg_gpu checkout under test.
# -----------------------------------------------------------------------

02_performance: 02_performance/benchmark_3R 02_performance/benchmark_simulated

# tskit's statistics against from_ts plus pg_gpu (Reviewer 3, point 3.5).
02_performance/tskit_comparison:
	$(call timed,$(PIXI_PY) 02_performance/scripts/tskit_comparison.py)

02_performance/benchmark_3R:
	$(call timed,$(PIXI_PY) 02_performance/scripts/benchmark_3R.py)

# Rebuild the 3R table and figures from the committed table, timing nothing.
02_performance/benchmark_3R_replot:
	$(call timed,$(PIXI_PY) 02_performance/scripts/benchmark_3R.py --replot)

02_performance/benchmark_simulated:
	$(call timed,$(PIXI_PY) 02_performance/scripts/benchmark_simulated.py)

# Rebuild the simulated-data figure from the committed table, timing nothing.
02_performance/benchmark_simulated_replot:
	$(call timed,$(PIXI_PY) 02_performance/scripts/benchmark_simulated.py --replot)

# pg_gpu against PLINK2 with both timed from a file to the result; for the
# comparison, run it on the same quiet host as the timing runs.
02_performance/benchmark_plink_from_file:
	$(call timed,$(PIXI_PY) 02_performance/scripts/benchmark_simulated.py --plink-from-file)

# The GRM of 50,000 simulated diploids: pg_gpu streaming a VCZ store against
# PLINK2 reading a .pgen. GRM_SCRATCH names where the data go (about 25 GB);
# for the comparison, run it on the same quiet host as the timing runs.
02_performance/grm_vs_plink:
	$(call timed,$(PIXI_PY) 02_performance/scripts/grm_vs_plink.py)

# -----------------------------------------------------------------------
# 03_scaling -- sample-size + variant-count sweeps
# -----------------------------------------------------------------------

03_scaling: 03_scaling/scaling_samples_variants

03_scaling/scaling_samples_variants:
	$(call timed,$(PIXI_PY) 03_scaling/scripts/scaling_samples_variants.py)

# -----------------------------------------------------------------------
# 05_application -- end-to-end Ag1000G workflow + lostruct
# build_populations writes 05_application/tables/population_assignments.json
# that ag1000g_workflow reads.
# -----------------------------------------------------------------------

05_application: 05_application/build_populations \
                05_application/ag1000g_workflow \
                05_application/ag1000g_lostruct \
                05_application/local_pca

05_application/build_populations:
	$(call timed,$(PIXI_PY) 05_application/scripts/build_populations.py)

05_application/ag1000g_workflow: 05_application/build_populations
	$(call timed,$(PIXI_PY) 05_application/scripts/ag1000g_workflow.py)

# Figure 2 without new timings: recompute the statistics but keep the
# committed timing table (figure_only), or draw from the saved plot data
# with no GPU work (replot).
05_application/ag1000g_workflow_figure_only: 05_application/build_populations
	$(call timed,$(PIXI_PY) 05_application/scripts/ag1000g_workflow.py --figure-only)

05_application/ag1000g_workflow_replot:
	$(call timed,$(PIXI_PY) 05_application/scripts/ag1000g_workflow.py --replot)

# The Figure 2 workflow in scikit-allel, timed (CPU only); for the
# comparison with pg_gpu, run it on the same quiet host as the timing runs.
05_application/ag1000g_workflow_allel: 05_application/build_populations
	$(call timed,$(PIXI_PY) 05_application/scripts/ag1000g_workflow_allel.py)

05_application/ag1000g_lostruct:
	$(call timed,$(PIXI_PY) 05_application/scripts/ag1000g_lostruct.py)

# Simulated-sweep local-PCA demo. Self-contained -- msprime + scipy + pg_gpu.
05_application/local_pca:
	$(call timed,$(PIXI_PY) 05_application/scripts/local_pca.py)

# -----------------------------------------------------------------------
# 06_simulated_genome_scan -- biobank-scale chr15 OOA scan
# simulate + ts_to_vcz run from a local .venv with stdpopsim (kept
# out of the pg_gpu pixi env on purpose); genome_scan_ooa + replot
# run in the pixi env. By default the scan reuses chr15.vcz on disk;
# `make 06_full` rebuilds it from the tree sequence.
# -----------------------------------------------------------------------

06_simulated_genome_scan: 06_simulated_genome_scan/genome_scan_ooa

06_full: 06_simulated_genome_scan/simulate \
         06_simulated_genome_scan/ts_to_vcz \
         06_simulated_genome_scan/genome_scan_ooa

06_simulated_genome_scan/simulate:
	$(call timed,$(VENV_PY) 06_simulated_genome_scan/scripts/simulate_ooa_genome.py --chromosomes 15 --num-samples 50000)

06_simulated_genome_scan/ts_to_vcz:
	$(call timed,$(VENV_PY) 06_simulated_genome_scan/scripts/ts_to_vcz.py --trees 06_simulated_genome_scan/data/ooa_2t12/chr15.trees)

06_simulated_genome_scan/genome_scan_ooa:
	$(call timed,$(PIXI_PY) 06_simulated_genome_scan/scripts/genome_scan_ooa.py)

06_simulated_genome_scan/replot:
	$(call timed,$(PIXI_PY) 06_simulated_genome_scan/scripts/replot.py)
