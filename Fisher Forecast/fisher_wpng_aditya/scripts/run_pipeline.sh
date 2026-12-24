#!/usr/bin/env bash
# =============================================================================
# run_pipeline.sh — w_p(r_p) + n_g Fisher pipeline, ONE STAGE GROUP PER INVOCATION.
#
# Nothing runs by default: you must name a mode. Modes are deliberately separate:
#   check         static only: python -m py_compile on every .py, bash -n on this file   (no imports of data, no I/O)
#   inspect       00_inspect_inputs.py            input validation (fast; reads FITS headers/positions, no computation)
#   inspect-deep  00_inspect_inputs.py --deep     + verifies EVERY wp cache entry against its catalogue (sha256, ~1-2 min)
#   smoke         00 + 01/02/03 --smoke + 04 --selftest   (writes ONLY to results/smoke/; 3 jackknife regions; alpha, Om)
#   compute       01 -> 02 -> 03                  full w_p / n_g jackknife + derivatives (default cache_merge mode: no pair counting)
#   fisher        04_fisher_wpng.py [options]     Fisher matrix from the stage 01-03 outputs
#   plot          05_corner_plot.py               corner plot + diagnostics from the stage 04 output
#
# Examples:
#   bash run_pipeline.sh check
#   bash run_pipeline.sh inspect
#   bash run_pipeline.sh smoke
#   bash run_pipeline.sh compute                  # refuses to overwrite existing outputs
#   bash run_pipeline.sh compute --overwrite      # explicit overwrite of results/ files from these stages only
#   bash run_pipeline.sh fisher --hod-step 2_5    # extra arguments are passed to 04
#   bash run_pipeline.sh plot
#
# Environment (defaults are the Pegasus paths of user cgowari.aditya; paths of other users are refused):
#   SAHYADRI_ROOT   /mnt/home/project/cgowari.aditya/Sahyadri
#   WP_SHARED_CACHE .../scripts_fisher_analysis/results_shared/cache   (READ-ONLY here; cache_merge mode never writes to it)
#   WPNG_OUT        <this directory>/results                            (all outputs; never results_shared/)
#   WPNG_WP_SOURCE  cache_merge (default) | corrfunc (needs Corrfunc + a batch job; computes into WPNG_OUT/cache only)
#   WPNG_NTHREADS   Corrfunc threads (corrfunc mode only)
#   WPNG_AS_COORD   As (default) | lnAs
#
# Scheduler: the cache_merge stages are light (FITS reading + hashing + NumPy). If your site requires batch execution, wrap
#   `bash run_pipeline.sh compute` in your own job script (copy the directives from your existing run_wp_shared.pbs; this file
#   contains no scheduler directives because the scheduler flavour was not verifiable from the supplied files).
#
# Exit codes of the Python stages: 0 ok, 1 validation/cache failure, 2 missing prerequisite, 3 implementation error.
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

: "${SAHYADRI_ROOT:=/mnt/home/project/cgowari.aditya/Sahyadri}"
: "${WPNG_OUT:=$HERE/results}"
export SAHYADRI_ROOT WPNG_OUT

PY="${PYTHON:-python}"

usage() { sed -n '2,32p' "${BASH_SOURCE[0]}"; }

guard_paths() {
    case "$SAHYADRI_ROOT$WPNG_OUT${WP_SHARED_CACHE:-}" in
        *csatsangi*) echo "REFUSING: a path belonging to another user (csatsangi) is configured." >&2; exit 64 ;;
    esac
    if [[ "$(basename "$WPNG_OUT")" == "results_shared" ]]; then
        echo "REFUSING: WPNG_OUT must not be results_shared (existing wp_shared.py outputs and cache)." >&2; exit 64
    fi
}

banner() {
    echo "======================================================================="
    echo "  $1"
    echo "  $(date)   SAHYADRI_ROOT=$SAHYADRI_ROOT"
    echo "  WPNG_OUT=$WPNG_OUT   WPNG_WP_SOURCE=${WPNG_WP_SOURCE:-cache_merge}"
    echo "======================================================================="
}

step() {   # step <description> <command...>
    local d="$1"; shift
    echo; echo "--- $d"; echo "    \$ $*"
    "$@"
}

[[ $# -ge 1 ]] || { usage; exit 64; }
MODE="$1"; shift

case "$MODE" in
    help|-h|--help) usage ;;

    check)   # static syntax checks only
        banner "static syntax check (no data access)"
        for f in _fits_reader.py config.py wpng_core.py 00_inspect_inputs.py 01_compute_wp_jackknife.py \
                 02_compute_wp_derivatives.py 03_compute_ng_stats.py 04_fisher_wpng.py 05_corner_plot.py; do
            step "py_compile $f" "$PY" -m py_compile "$f"
        done
        step "bash -n run_pipeline.sh" bash -n "$HERE/run_pipeline.sh"
        echo; echo "static checks passed"
        ;;

    inspect|inspect-deep)
        guard_paths
        banner "input validation"
        if [[ "$MODE" == "inspect-deep" ]]; then
            step "00 inspect inputs (deep)" "$PY" 00_inspect_inputs.py --deep
        else
            step "00 inspect inputs" "$PY" 00_inspect_inputs.py
        fi
        ;;

    smoke)   # writes only to $WPNG_OUT/smoke
        guard_paths
        banner "smoke test (outputs in $WPNG_OUT/smoke; 3 jackknife regions; alpha and Om only)"
        step "00 inspect inputs"          "$PY" 00_inspect_inputs.py
        step "01 jackknife (smoke)"       "$PY" 01_compute_wp_jackknife.py --smoke --overwrite
        step "02 derivatives (smoke)"     "$PY" 02_compute_wp_derivatives.py --smoke --overwrite
        step "03 n_g stats (smoke)"       "$PY" 03_compute_ng_stats.py --smoke --overwrite
        step "04 Fisher machinery selftest (synthetic, no I/O)" "$PY" 04_fisher_wpng.py --selftest
        echo; echo "smoke test finished"
        ;;

    compute)
        guard_paths
        OVER=()
        for a in "$@"; do
            [[ "$a" == "--overwrite" ]] && OVER=(--overwrite) || { echo "compute accepts only --overwrite (got '$a')" >&2; exit 64; }
        done
        banner "full computation: stages 01 -> 02 -> 03"
        step "01 jackknife"    "$PY" 01_compute_wp_jackknife.py "${OVER[@]}"
        step "02 derivatives"  "$PY" 02_compute_wp_derivatives.py "${OVER[@]}"
        step "03 n_g stats"    "$PY" 03_compute_ng_stats.py "${OVER[@]}"
        ;;

    fisher)
        guard_paths
        banner "Fisher matrix (stage 04)"
        step "04 Fisher" "$PY" 04_fisher_wpng.py "$@"
        ;;

    plot)
        guard_paths
        banner "corner plot and diagnostics (stage 05)"
        step "05 plots" "$PY" 05_corner_plot.py "$@"
        ;;

    *) echo "unknown mode '$MODE'" >&2; usage; exit 64 ;;
esac
