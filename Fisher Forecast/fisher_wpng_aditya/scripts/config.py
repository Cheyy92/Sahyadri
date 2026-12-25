"""
config.py — single source of truth for the w_p(r_p) + n_g Fisher pipeline.

No side effects on import (no printing, no directory creation).
Every path can be overridden with an environment variable so the same files run on Pegasus and on a Mac.

Tags used below
    [VERIFIED]  checked against source code / simulation configuration files
    [CONFIRM]   an assumption that you or your supervisor must confirm
"""
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# ----------------------------------------------------------------------------- paths (Pegasus defaults)
REPO_ROOT = Path(os.environ.get("SAHYADRI_ROOT", "/mnt/home/project/cgowari.aditya/Sahyadri"))
SCRIPTS_ROOT = Path(os.environ.get(
    "WPNG_SCRIPTS_ROOT",
    "/mnt/home/project/cgowari.aditya/jupy-codes/Mock_catalog_project/scripts_fisher_analysis"))

DERIV_DIR = REPO_ROOT / "Derivatives"
JK_DIR = REPO_ROOT / "JackKnife" / "rsd_results"
FID_DIR = REPO_ROOT / "Fiducial catalogs"
JK_FILE = JK_DIR / "gpos_jackknife_rsd_100.fits"

WP_SHARED_PY = SCRIPTS_ROOT / "wp_shared.py"                      # provenance only; never imported
WP_SHARED_CACHE = Path(os.environ.get("WP_SHARED_CACHE", SCRIPTS_ROOT / "results_shared" / "cache"))

OUT_DIR = Path(os.environ.get("WPNG_OUT", HERE / "results"))  # dedicated output dir: fisher_wpng_aditya/results (never results_shared/)
SMOKE_DIR = OUT_DIR / "smoke"

# ----------------------------------------------------------------------------- box / catalogue  [VERIFIED]
LBOX = 200.0                  # box side [Mpc/h] (units assumed comoving Mpc/h: FITS files carry no units) [CONFIRM]
VBOX = LBOX ** 3
NJN = 100                     # 10 x 10 grid of (x,y) columns, full z; 2-D mask, LOS = z
EXPECTED_N_CEN = 246_686
EXPECTED_N_SAT = 93_046
EXPECTED_NGAL = EXPECTED_N_CEN + EXPECTED_N_SAT      # 339,732
NTHREADS = int(os.environ.get("WPNG_NTHREADS", "4"))

# ----------------------------------------------------------------------------- w_p binning (ONE configuration)
# DECISION (please confirm): the default reuses the 129 wp evaluations that wp_shared.py already computed, verified
# and cached on the 50-bin grid 0.5-30 Mpc/h. Corrfunc's natural estimator is DD/RR with an analytic RR, so wp on any
# coarser grid whose edges are a subset of the fine edges is recovered EXACTLY (see wpng_core.fine_to_coarse):
# no new pair counting is needed, no Corrfunc, no Pegasus compute.
#   cache_merge: 15 bins = groups of 3 fine bins, 0.5 -> 19.9 Mpc/h   (upper edge ~ the 20 Mpc/h jackknife column width)
#   corrfunc   : your original 12 bins, 0.3 -> 20 Mpc/h, computed directly with Corrfunc (needs ~129 pair-count runs)
WP_SOURCE = os.environ.get("WPNG_WP_SOURCE", "cache_merge")
PI_MAX = 40.0                 # [VERIFIED] same as wp_shared.py / config.PIMAX

if WP_SOURCE == "cache_merge":
    FINE_EDGES = np.logspace(np.log10(0.5), np.log10(30.0), 50 + 1)   # must be bit-identical to wp_shared RP_BINS
    FINE_START, FINE_PER_COARSE, N_RP_BINS = 0, 3, 15
    CACHE_DIR = WP_SHARED_CACHE                                       # READ-ONLY in this mode
elif WP_SOURCE == "corrfunc":
    FINE_EDGES = np.logspace(np.log10(0.3), np.log10(20.0), 12 + 1)
    FINE_START, FINE_PER_COARSE, N_RP_BINS = 0, 1, 12
    CACHE_DIR = OUT_DIR / "cache"
else:
    raise ValueError(f"WPNG_WP_SOURCE must be 'cache_merge' or 'corrfunc', got {WP_SOURCE!r}")

RP_EDGES = FINE_EDGES[FINE_START: FINE_START + FINE_PER_COARSE * N_RP_BINS + 1: FINE_PER_COARSE]
RP_MIN, RP_MAX = float(RP_EDGES[0]), float(RP_EDGES[-1])
RP_CENTS = np.sqrt(RP_EDGES[:-1] * RP_EDGES[1:])

# ----------------------------------------------------------------------------- fiducial cosmology  [VERIFIED]
# Source: sahyadri-sandbox/config/transfer/sahyadri/class_default2048.ini (git history of the Sahyadri repo).
# NOTE: the original config.py called this "AbacusSummit c000 / Planck 2018": that is not the Sahyadri simulation.
FID_COSMO = dict(Om=0.3137721, ns=0.9649, h=0.6736, As=2.098903e-9)

# Absolute finite-difference steps, copied from Derivatives/vvf_derivative_cosm.py (the script Chetan used).
# [CONFIRM] that they equal the actual parameter offsets of the var_X_p/m2048 simulations (the variation-run parameter
# files are not in the repository) and that plus/minus are symmetric about the fiducial. As is 10% of its fiducial,
# the others ~5%.  The original config.py used 0.020 for all (invented, from the wrong simulation suite): wrong by
# factors 0.8 (Om), 2.4 (ns), 1.7 (h) and 5 (As).
COSMO_DELTA = dict(Om=0.01569, ns=0.048245, h=0.03368, As=2.0989e-10)
COSMO_DELTA_REL = {k: COSMO_DELTA[k] / FID_COSMO[k] for k in COSMO_DELTA}
COSMO_PARAMS = ["Om", "ns", "h", "As"]

# ----------------------------------------------------------------------------- HOD steps  [VERIFIED]
# gen_var_cat.py multiplies the fiducial dict value by (1 +/- p/100); kappa is varied directly, M0 never separately.
HOD_STEPS = {"5": 0.05, "2_5": 0.025}      # folder tag -> fractional step
HOD_STEP_PRIMARY = "5"                     # Chetan's Fisher notebook reads derivatives/5/
HOD_PARAMS = ["alpha", "kappa", "sigma", "logM1", "logMcut"]
HOD_FILE_STEM = {"alpha": "alpha", "kappa": "kappa", "sigma": "sigma", "logM1": "M1", "logMcut": "Mcut"}

# ----------------------------------------------------------------------------- parameter vector
PARAM_NAMES = ["alpha", "kappa", "sigma", "logM1", "logMcut", "Om", "ns", "h", "As"]
N_PARAMS = len(PARAM_NAMES)

# Fisher coordinates. Derivatives are ALWAYS with respect to the physical coordinate (log10 M for the masses,
# the parameter itself otherwise). "As" can be changed to "lnAs": an explicit coordinate transformation.
AS_COORDINATE = os.environ.get("WPNG_AS_COORD", "As")      # 'As' | 'lnAs'

# Purely numerical column scaling used only to make F well conditioned before inversion. It is undone exactly
# (C_theta = S C_s S). Mass columns are already logarithmic coordinates -> scale 1 dex.
def param_scale(fid):
    s = np.abs(np.asarray(fid, float)).copy()
    for j, n in enumerate(PARAM_NAMES):
        if n in ("logM1", "logMcut"):
            s[j] = 1.0
    if AS_COORDINATE == "lnAs":
        s[PARAM_NAMES.index("As")] = 1.0
    return s

# ----------------------------------------------------------------------------- covariance / Fisher policy
CROSS_COV = "full"            # 'full' (default, required for a defensible forecast) | 'zero' (explicit approximation)
HARTLAP = "apply"             # 'apply' | 'none'; see 04_fisher_wpng.py for why this is only an approximation here
WP_ESTIMATOR = "corrected"    # which jackknife realizations feed the covariance: 'corrected' | 'raw'
RANK_TOL_FACTOR = 10.0        # numerical rank tolerance: 10 * p * eps * lambda_max
WEAK_SIGMA_OVER_SCALE = 1.0   # flag a parameter as weakly constrained if sigma_marg > 1.0 * scale (100% of fiducial / 1 dex)
COND_WARN = 1e10              # heuristic

# derivative-stability heuristics (flags, not verdicts)
DERIV_REL_CHECK, DERIV_REL_UNSTABLE, DERIV_FLIP_UNSTABLE = 0.2, 0.5, 0.25
MEAN_WARN, MEAN_FAIL = 0.005, 0.02       # |JK mean / full - 1| after hole correction
