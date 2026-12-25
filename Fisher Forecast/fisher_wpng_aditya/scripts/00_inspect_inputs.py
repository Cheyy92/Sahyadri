"""
00_inspect_inputs.py — validate every input of the w_p + n_g pipeline. Computes nothing expensive.

    python 00_inspect_inputs.py            # structure + counts + strict mask + cache coverage (fast)
    python 00_inspect_inputs.py --deep     # additionally verify EVERY cache entry against its catalogue (sha256; ~1-2 min)

Findings are reported in four separate categories so that a missing file is never mistaken for a scientific failure:
    MISSING PREREQUISITE   an input does not exist (yet)            -> exit code 2
    VALIDATION FAILURE     an input exists but is scientifically/structurally wrong -> exit code 1
    IMPLEMENTATION ERROR   the check itself crashed (a bug)         -> exit code 3
    OPTIONAL               informational only (e.g. outputs of later stages, VVF files are NOT required)
"""
import argparse
import importlib
import json

import numpy as np

import config as C
import wpng_core as K
from _fits_reader import bintable_info

RES = []     # (category, label, detail)


def check(label, fn, optional=False):
    try:
        detail = fn()
        RES.append(("OK", label, detail or ""))
    except (K.MissingPrerequisite, FileNotFoundError) as e:
        RES.append(("OPTIONAL" if optional else "MISSING PREREQUISITE", label, str(e)))
    except (K.ValidationError, K.CacheError) as e:
        RES.append(("VALIDATION FAILURE", label, str(e)))
    except Exception as e:                                   # a crash inside the check itself
        RES.append(("IMPLEMENTATION ERROR", label, f"{type(e).__name__}: {e}"))


def c_env():
    out = []
    for m in ("numpy", "scipy", "astropy", "matplotlib"):
        try:
            out.append(f"{m} {importlib.import_module(m).__version__}")
        except ImportError as e:
            raise K.MissingPrerequisite(f"python package '{m}' is not importable ({e})")
    return ", ".join(out)


def c_corrfunc():
    try:
        import Corrfunc
        return f"Corrfunc {Corrfunc.__version__}"
    except ImportError:
        raise K.MissingPrerequisite("Corrfunc not importable (required only when WPNG_WP_SOURCE=corrfunc)")


def c_paths():
    for p, what in ((C.REPO_ROOT, "REPO_ROOT"), (C.DERIV_DIR, "Derivatives/"), (C.FID_DIR, "Fiducial catalogs/"),
                    (C.JK_DIR, "JackKnife/rsd_results/")):
        if not p.is_dir():
            raise K.MissingPrerequisite(f"{what} not found: {p}")
    return f"REPO_ROOT={C.REPO_ROOT}"


def c_binning():
    assert len(C.RP_EDGES) == C.N_RP_BINS + 1
    msg = (f"source={C.WP_SOURCE}: {C.N_RP_BINS} bins, rp {C.RP_MIN:.3f}-{C.RP_MAX:.3f} Mpc/h, pimax {C.PI_MAX}, "
           f"fine bins per bin {C.FINE_PER_COARSE}, Lbox {C.LBOX}")
    if C.WP_SOURCE == "cache_merge":
        f0 = C.CACHE_DIR / "fiducial.meta.json"
        K.need_file(f0, "wp_shared cache metadata (fiducial)")
        key = json.loads(f0.read_text())["key"]
        if key.get("rp_edges_sha256") != K.sha_arr(C.FINE_EDGES):
            raise K.ValidationError("config FINE_EDGES differ from the edges recorded in the wp_shared cache")
        msg += " | fine edges == wp_shared cache edges (sha256 match)"
    return msg


def c_catalogue_pair(cen, sat, expect=None):
    n = 0
    for p in (cen, sat):
        info = bintable_info(p)
        names = [c[0].lower() for c in info["columns"]]
        miss = [c for c in "xyz" if c not in names]
        if miss:
            raise K.ValidationError(f"{p}: missing columns {miss} (has {names})")
        n += info["nrows"]
    return n


def c_fiducial():
    pos, n_c, n_s = K.load_fiducial()
    return (f"{n_c} centrals + {n_s} satellites = {len(pos)} (expected {C.EXPECTED_NGAL}); "
            f"x,y,z wrapped into [0,{C.LBOX}) (no rows dropped)")


def c_mask():
    pos, _, _ = K.load_fiducial()
    reg, counts = K.load_mask(pos)
    return (f"{len(reg)} rows, {len(counts)} regions (labels 0..{C.NJN - 1}), per-region N {counts.min()}-{counts.max()}, "
            f"mask == catalogue to 1e-9, labels == 10x10 column-grid geometry (equal-volume columns)")


def c_hod_cats():
    n = 0
    for tag in C.HOD_STEPS:
        for p in C.HOD_PARAMS:
            for sg in ("plus", "minus"):
                _, _, c, s = K.hod_job(p, sg, tag)
                c_catalogue_pair(c, s)
                n += 1
    return f"{n} catalogue pairs (5 params x 2 steps x plus/minus): files, x/y/z columns, header row counts OK"


def c_cosmo_cats():
    n = 0
    for p in C.COSMO_PARAMS:
        for sg in ("plus", "minus"):
            _, _, c, s = K.cosmo_job(p, sg)
            c_catalogue_pair(c, s)
            n += 1
    return f"{n} catalogue pairs (4 params x plus/minus) OK"


def c_hodutils():
    f = K.hod_fiducials()
    return "fiducial HOD: " + ", ".join(f"{k}={v:.5g}" for k, v in f.items())


def c_cache_coverage():
    names = K.expected_cache_names()
    miss = [n for n in names if not (C.CACHE_DIR / f"{n}.npy").exists()]
    nometa = [n for n in names if (C.CACHE_DIR / f"{n}.npy").exists() and not (C.CACHE_DIR / f"{n}.meta.json").exists()]
    if C.WP_SOURCE == "cache_merge":
        if miss:
            raise K.MissingPrerequisite(f"{len(miss)}/{len(names)} wp cache entries missing in {C.CACHE_DIR} (first: {miss[:3]})")
        if nometa:
            raise K.CacheError(f"{len(nometa)} cache entries have no metadata (run wp_shared.py adopt-cache): {nometa[:3]}")
        return f"all {len(names)} wp_shared cache entries present with metadata ({C.CACHE_DIR})"
    return f"corrfunc mode: {len(names) - len(miss)}/{len(names)} entries already cached in {C.CACHE_DIR}"


def c_deep():
    prov = K.WpProvider()
    n = 0
    for name, pos, extra in K.iter_wp_jobs():
        prov.fine(name, pos, extra)           # verifies metadata vs catalogue sha256; in cache_merge mode never computes
        n += 1
    return f"{n} cache entries verified against their catalogues (positions sha256, N, box, pimax, edges, region/step tags)"


def c_outputs():
    have = [p.name for p in sorted(C.OUT_DIR.glob("0*"))] if C.OUT_DIR.is_dir() else []
    return f"{C.OUT_DIR}: {have if have else 'no stage outputs yet'}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deep", action="store_true")
    a = ap.parse_args()
    print("=" * 78 + "\nINPUT VALIDATION: w_p(r_p) + n_g Fisher pipeline  (VVF inputs are not required)\n" + "=" * 78)
    check("python environment", c_env)
    check("Corrfunc", c_corrfunc, optional=(C.WP_SOURCE == "cache_merge"))
    check("repository paths", c_paths)
    check("binning configuration", c_binning)
    check("fiducial catalogue", c_fiducial)
    check("jackknife mask (strict)", c_mask)
    check("HOD variant catalogues", c_hod_cats)
    check("cosmology variant catalogues", c_cosmo_cats)
    check("hod_utils / fiducial HOD", c_hodutils)
    check("wp cache coverage", c_cache_coverage)
    if a.deep:
        check("wp cache deep verification", c_deep)
    check("previous stage outputs", c_outputs, optional=True)

    cats = ["MISSING PREREQUISITE", "VALIDATION FAILURE", "IMPLEMENTATION ERROR", "OPTIONAL", "OK"]
    for cat in cats:
        rows = [r for r in RES if r[0] == cat]
        if rows:
            print(f"\n--- {cat} ({len(rows)}) ---")
            for _, label, detail in rows:
                print(f"  {label}: {detail}")
    n = {c: sum(r[0] == c for r in RES) for c in cats}
    print("\nSUMMARY: " + ", ".join(f"{n[c]} {c.lower()}" for c in cats))
    if n["IMPLEMENTATION ERROR"]:
        return 3
    if n["VALIDATION FAILURE"]:
        return 1
    if n["MISSING PREREQUISITE"]:
        return 2
    print("All required inputs are present and consistent. Next: python 01_compute_wp_jackknife.py")
    return 0


if __name__ == "__main__":
    K.guarded_main(main)
