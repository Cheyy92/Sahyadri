"""
wpng_core.py — logic shared by the w_p + n_g pipeline scripts.

The scientifically validated parts are PORTED from wp_shared.py (not imported: wp_shared.py imports hod_pipeline,
Corrfunc and a *different* config.py, which would clash with this directory's config.py):
    load_mask (strict), hole_factors, check_covariance, jk_stats, pca_report, cache-entry verification.
`hole_factors` is numerically identical to wp_shared.hole_factors for the same edges (checked in the test-suite).

Facts verified from source (see wp_shared.py header for the full list)
  V1 Corrfunc wp (theory/wp/countpairs_wp_impl.c.src):  wp_i = (DD_i/RR_i - 1) * 2 pimax,
                                                         RR_i = N(N-1)/L^3 * pi (r_hi^2 - r_lo^2) * 2 pimax
     -> wp on a coarser grid whose edges are a subset of the fine edges is recovered exactly from DD_i and RR_i.
  V2 The delete-one jackknife with this estimator is biased by the removed column (analytic correction below).
"""
import hashlib
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import config as C
from _fits_reader import FitsReadError, bintable_info, read_bintable


class ValidationError(RuntimeError):
    """A scientific / numerical validation check failed."""


class CacheError(RuntimeError):
    """A cached wp evaluation is stale, legacy (no metadata) or malformed."""


class MissingPrerequisite(RuntimeError):
    """An input the stage needs does not exist yet (not a defect of the stage itself)."""


def log(msg):
    print(time.strftime("[%H:%M:%S] ") + str(msg), flush=True)


def sha_arr(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float64).tobytes()).hexdigest()


def md5_file(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def need_file(p, what):
    if not Path(p).is_file():
        raise MissingPrerequisite(f"{what} not found: {p}")


# ----------------------------------------------------------------------------- catalogues + mask
def hod_cat_paths(stem, sign, tag):
    d = C.DERIV_DIR / f"{sign}_{tag}"
    return d / f"centrals_rsd_{stem}.fits", d / f"satellites_rsd_{stem}.fits"


def cosmo_cat_paths(p, sign):
    d = C.DERIV_DIR / f"var_{p}_{'p' if sign == 'plus' else 'm'}2048"
    return d / "centrals_rsd.fits", d / "satellites_rsd.fits"


def count_rows(cen_path, sat_path):
    """Galaxy count from the FITS headers only (cheap)."""
    n = 0
    for p in (cen_path, sat_path):
        need_file(p, "galaxy catalogue")
        n += bintable_info(p)["nrows"]
    return n


def load_positions(cen_path, sat_path, return_counts=False):
    """centrals then satellites; x,y,z wrapped into [0, LBOX). No filtering is ever applied."""
    parts, counts = [], []
    for p in (cen_path, sat_path):
        need_file(p, "galaxy catalogue")
        try:
            n_hdr = bintable_info(p)["nrows"]
            cols = read_bintable(p, columns=("x", "y", "z"))
        except FitsReadError as e:
            raise ValidationError(str(e))
        a = np.column_stack([cols[c].astype(np.float64) for c in "xyz"])
        if a.shape[0] != n_hdr:
            raise ValidationError(f"{p}: read {a.shape[0]} rows, header says {n_hdr}")
        if not np.all(np.isfinite(a)):
            raise ValidationError(f"{p}: non-finite coordinates")
        parts.append(a)
        counts.append(n_hdr)
    pos = np.vstack(parts) % C.LBOX
    pos = np.where(pos >= C.LBOX, pos - C.LBOX, pos)
    if not (pos.min() >= 0 and pos.max() < C.LBOX):
        raise ValidationError("wrapped positions are not inside [0, LBOX)")
    return (pos, counts[0], counts[1]) if return_counts else pos


def load_fiducial():
    cen, sat = C.FID_DIR / "centrals_rsd.fits", C.FID_DIR / "satellites_rsd.fits"
    pos, n_c, n_s = load_positions(cen, sat, return_counts=True)
    if (n_c, n_s) != (C.EXPECTED_N_CEN, C.EXPECTED_N_SAT):
        raise ValidationError(f"fiducial catalogue has {n_c} centrals + {n_s} satellites, expected "
                              f"{C.EXPECTED_N_CEN} + {C.EXPECTED_N_SAT}")
    return pos, n_c, n_s


def load_mask(pos):
    """Read + STRICTLY validate the verified 100-region mask. Never regenerates it."""
    need_file(C.JK_FILE, "jackknife mask file")
    try:
        cols = read_bintable(C.JK_FILE)
    except FitsReadError as e:
        raise ValidationError(str(e))
    names = list(cols)
    if names != ["col0", "col1", "col2", "col3"]:
        raise ValidationError(f"mask columns are {names}, expected col0..col3")
    arr = np.column_stack([cols[c].astype(np.float64) for c in names])
    if arr.shape != (len(pos), 4):
        raise ValidationError(f"mask shape {arr.shape} != ({len(pos)}, 4): different galaxy count/order")
    if not np.all(np.isfinite(arr)):
        raise ValidationError("mask contains non-finite values")
    gp, lab = arr[:, :3], arr[:, 3]
    if not np.allclose(gp, pos, rtol=0, atol=1e-9):
        bad = np.where(np.abs(gp - pos).max(1) > 1e-9)[0]
        raise ValidationError(f"mask positions differ from the catalogue in {len(bad)} rows "
                              f"(first {bad[:5].tolist()}, max |diff| {np.abs(gp - pos).max():.3g})")
    if not np.all(lab == np.round(lab)):
        raise ValidationError("mask region labels are not integers")
    reg = lab.astype(np.int64)
    if reg.min() != 0 or reg.max() != C.NJN - 1:
        raise ValidationError(f"region labels span [{reg.min()}, {reg.max()}], expected [0, {C.NJN - 1}]")
    counts = np.bincount(reg, minlength=C.NJN)        # safe: labels validated as non-negative ints < NJN
    if counts.shape != (C.NJN,) or counts.sum() != len(reg):
        raise ValidationError("region count bookkeeping failed")
    if (counts == 0).any():
        raise ValidationError(f"empty regions: {np.where(counts == 0)[0].tolist()}")
    nx = int(round(np.sqrt(C.NJN)))
    if nx * nx != C.NJN:
        raise ValidationError("NJN must be a perfect square for the 2-D mask")
    ix = np.mod(np.floor(nx * gp[:, 0] / C.LBOX).astype(np.int64), nx)
    iy = np.mod(np.floor(nx * gp[:, 1] / C.LBOX).astype(np.int64), nx)
    mism = int((nx * ix + iy != reg).sum())
    if mism:
        raise ValidationError(f"{mism} region labels disagree with the (x,y) {nx}x{nx} column-grid geometry")
    # equal-volume property of the retained volume used for n_g: every region is one a x a x L column, a = L/nx
    return reg, counts


# ----------------------------------------------------------------------------- wp job naming (identical to wp_shared.py)
def mask_sha(reg):
    return hashlib.sha256(np.asarray(reg, dtype=np.int64).tobytes()).hexdigest()


def jk_extra(k, msha):
    return {"kind": "jackknife", "region": int(k), "mask_labels_sha256": msha}


def hod_job(param, sign, tag):
    """cache name, verification extras, catalogue paths for an HOD variant (param = internal name, e.g. 'logM1')."""
    stem = C.HOD_FILE_STEM[param]
    c, s = hod_cat_paths(stem, sign, tag)
    return f"hod_{stem}_{sign}{tag}", {"kind": "hod", "param": stem, "sign": sign, "step_tag": tag}, c, s


def cosmo_job(p, sign):
    c, s = cosmo_cat_paths(p, sign)
    return f"cosmo_{p}_{sign}", {"kind": "cosmo", "param": p, "sign": sign}, c, s


def iter_wp_jobs():
    """Every wp evaluation the pipeline needs: (cache name, positions, extras). Lazy: one catalogue in memory at a time."""
    pos, _, _ = load_fiducial()
    yield "fiducial", pos, {"kind": "fiducial"}
    reg, _ = load_mask(pos)
    msha = mask_sha(reg)
    for k in range(C.NJN):
        yield f"jk_{k:03d}", pos[reg != k], jk_extra(k, msha)
    for tag in C.HOD_STEPS:
        for p in C.HOD_PARAMS:
            for sign in ("plus", "minus"):
                name, extra, c, s = hod_job(p, sign, tag)
                yield name, load_positions(c, s), extra
    for p in C.COSMO_PARAMS:
        for sign in ("plus", "minus"):
            name, extra, c, s = cosmo_job(p, sign)
            yield name, load_positions(c, s), extra


def expected_cache_names():
    names = ["fiducial"] + [f"jk_{k:03d}" for k in range(C.NJN)]
    for tag in C.HOD_STEPS:
        for p in C.HOD_PARAMS:
            names += [hod_job(p, sg, tag)[0] for sg in ("plus", "minus")]
    for p in C.COSMO_PARAMS:
        names += [cosmo_job(p, sg)[0] for sg in ("plus", "minus")]
    return names


# ----------------------------------------------------------------------------- jackknife hole correction (ported)
def hole_factors(edges, lbox=C.LBOX, njn=C.NJN, nr=80, nphi=720):
    """
    Multiplicative correction c(rp) to (1+xi) for a delete-one sample with Corrfunc's periodic estimator.

    Deleting one column (side a = L/sqrt(njn) in x,y, full length in z) leaves volume V_W = (1-f)V, f = a^2/L^2.
    Corrfunc normalises with the N_k galaxies it is given and the FULL box volume (V1), so for homogeneous galaxies
        DD/RR_corrfunc = (1+xi) g(rp)/(1-f)^2 ,  g = 1 - 2f + <overlap of the hole with itself shifted by rp>
    (azimuth-averaged, weight ~ r dr). The overlap (a-|dx|)+(a-|dy|)+/L^2 does not depend on pi because the hole spans
    all of z, hence   wp_corr = c (wp_raw + 2 pimax) - 2 pimax ,  c = (1-f)^2 / g.   Valid only for the 2-D column mask.
    """
    a = lbox / np.sqrt(njn)
    f = a * a / lbox ** 2
    ph = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
    G = np.empty(len(edges) - 1)
    for i in range(len(G)):
        r = np.linspace(edges[i], edges[i + 1], nr + 1)
        r = 0.5 * (r[1:] + r[:-1])
        o = (np.clip(a - r[:, None] * np.abs(np.cos(ph))[None], 0, None)
             * np.clip(a - r[:, None] * np.abs(np.sin(ph))[None], 0, None)) / lbox ** 2
        w = np.repeat(r[:, None], nphi, axis=1)
        G[i] = 1 - 2 * f + (o * w).sum() / w.sum()
    return (1 - f) ** 2 / G


def fine_to_coarse(rp_fine, wp_fine, n_gal, c_fine=None):
    """
    Exact re-binning of a Corrfunc wp evaluation (V1): DD_i = (wp_i/(2 pimax) + 1) RR_i, RR additive over shells.
    `c_fine` (optional) is the per-fine-bin hole correction, applied to DD before merging.
    Returns (rp_coarse, wp_coarse) on C.RP_EDGES. For C.FINE_PER_COARSE == 1 this is the identity (+ optional correction).
    """
    e = C.FINE_EDGES
    sl = slice(C.FINE_START, C.FINE_START + C.FINE_PER_COARSE * C.N_RP_BINS)
    shell = np.pi * (e[1:] ** 2 - e[:-1] ** 2) * 2 * C.PI_MAX
    rr = n_gal * (n_gal - 1.0) / C.LBOX ** 3 * shell
    dd0 = (np.asarray(wp_fine) / (2 * C.PI_MAX) + 1.0) * rr
    dd = dd0 if c_fine is None else dd0 * c_fine
    m, g = C.N_RP_BINS, C.FINE_PER_COARSE
    ddg, rrg = dd[sl].reshape(m, g).sum(1), rr[sl].reshape(m, g).sum(1)
    wp = 2 * C.PI_MAX * (ddg / rrg - 1.0)
    rp = (dd0[sl] * np.asarray(rp_fine)[sl]).reshape(m, g).sum(1) / dd0[sl].reshape(m, g).sum(1)
    return rp, wp


# ----------------------------------------------------------------------------- covariance diagnostics (ported)
def check_covariance(cov, n_real, label=""):
    """Strict checks. Raises ValidationError. Returns (symmetrised cov, report dict)."""
    tag = f"[{label}] " if label else ""
    cov = np.asarray(cov, float)
    p = cov.shape[0]
    if cov.shape != (p, p):
        raise ValidationError(f"{tag}covariance is not square: {cov.shape}")
    if not np.all(np.isfinite(cov)):
        raise ValidationError(f"{tag}non-finite covariance entries")
    asym = np.abs(cov - cov.T).max() / np.abs(cov).max()
    if asym > 1e-12:
        raise ValidationError(f"{tag}covariance not symmetric: max relative asymmetry {asym:.3e} > 1e-12")
    cov = 0.5 * (cov + cov.T)
    dg = np.diag(cov)
    if not np.all(dg > 0):
        raise ValidationError(f"{tag}non-positive diagonal at {np.where(dg <= 0)[0].tolist()}")
    err = np.sqrt(dg)
    corr = cov / np.outer(err, err)
    if np.abs(np.diag(corr) - 1).max() > 1e-12:
        raise ValidationError(f"{tag}correlation diagonal deviates from 1")
    if np.abs(corr).max() > 1 + 1e-9:
        raise ValidationError(f"{tag}|correlation| exceeds 1 by {np.abs(corr).max() - 1:.3e}")
    # eigenvalues of the CORRELATION matrix: scale-free (joint wp+n_g covariances mix units), same definiteness
    ev = np.linalg.eigvalsh(corr)
    tol = 10 * p * np.finfo(float).eps * ev.max()
    if ev.min() < -tol:
        raise ValidationError(f"{tag}materially negative eigenvalue {ev.min():.3e} (roundoff tol {tol:.3e})")
    if ev.min() <= tol:
        raise ValidationError(f"{tag}numerically singular: min eig of correlation matrix {ev.min():.3e} <= {tol:.3e}")
    if n_real - 1 < p:
        raise ValidationError(f"{tag}only {n_real} realizations for {p} data points: rank-deficient by construction")
    hart = (n_real - p - 2) / (n_real - 1)
    if hart <= 0:
        raise ValidationError(f"{tag}Hartlap factor {hart:.3f} <= 0 (n={n_real}, p={p})")
    rep = {"dim": p, "n_realizations": int(n_real), "min_eig_corr": float(ev.min()), "max_eig_corr": float(ev.max()),
           "eig_tol": float(tol), "cond_corr": float(ev.max() / ev.min()), "rank": int((ev > tol).sum()),
           "max_rel_asymmetry": float(asym), "hartlap_nominal": float(hart),
           "corr_min": float(corr.min()), "corr_max_offdiag": float((corr - np.eye(p)).max())}
    return cov, rep


def jk_stats(W, label=""):
    """W: (n_realizations, n_data). Delete-one jackknife: C = (n-1)/n sum (d_k - mean)(d_k - mean)^T."""
    n = W.shape[0]
    mean = W.mean(0)
    d = W - mean
    cov, rep = check_covariance((n - 1) / n * (d.T @ d), n, label)
    err = np.sqrt(np.diag(cov))
    return mean, cov, cov / np.outer(err, err), err, rep


def pca_report(W, counts_removed):
    d = W - W.mean(0)
    sd = d.std(0)
    sd[sd == 0] = 1.0
    u, s, _ = np.linalg.svd(d / sd, full_matrices=False)
    share = s ** 2 / (s ** 2).sum()
    amp = u[:, 0] * s[0]
    c = float(np.corrcoef(amp, counts_removed)[0, 1]) if len(counts_removed) == len(amp) else float("nan")
    return {"pc1_share": float(share[0]), "pc2_share": float(share[1]), "corr_pc1_vs_region_ngal": c}


# ----------------------------------------------------------------------------- wp provider (cache-merge or Corrfunc)
class WpProvider:
    """
    fine(name, pos, extra) -> (rp_fine, wp_fine) on C.FINE_EDGES.

    cache_merge: reads wp_shared.py's cache READ-ONLY and verifies, for every entry, that its metadata matches the
                 catalogue positions (sha256), galaxy count, box, pimax and fine edges. It never computes anything.
    corrfunc   : same verification on its own cache (C.CACHE_DIR); missing entries are computed with Corrfunc.
    """
    VERIFY = ("name", "n_gal", "pos_sha256", "lbox", "pimax", "n_rp", "rp_edges_sha256")

    def __init__(self, nthreads=None, cache_dir=None):
        self.mode = C.WP_SOURCE
        self.cache = Path(cache_dir) if cache_dir else Path(C.CACHE_DIR)
        self.nthreads = nthreads or C.NTHREADS
        self.seen = {}      # provenance of the entries actually used

    def _expected(self, name, pos, extra):
        d = {"name": name, "n_gal": int(len(pos)), "pos_sha256": sha_arr(pos), "lbox": float(C.LBOX),
             "pimax": float(C.PI_MAX), "n_rp": int(len(C.FINE_EDGES) - 1), "rp_edges_sha256": sha_arr(C.FINE_EDGES)}
        d.update(extra or {})
        return d

    def fine(self, name, pos, extra=None):
        npy, mj = self.cache / f"{name}.npy", self.cache / f"{name}.meta.json"
        exp = self._expected(name, pos, extra)
        if npy.exists():
            if not mj.exists():
                raise CacheError(f"{name}: cache entry has no .meta.json (legacy). Run "
                                 f"`python wp_shared.py adopt-cache` first.")
            key = json.loads(mj.read_text())["key"]
            diff = {k: (key.get(k), v) for k, v in exp.items() if key.get(k) != v}
            if diff:
                raise CacheError(f"{name}: cache entry does not match the inputs of this pipeline: "
                                 + "; ".join(f"{k}: cached={a!r} now={b!r}" for k, (a, b) in diff.items()))
            a = np.load(npy)
            if a.shape != (2, len(C.FINE_EDGES) - 1) or not np.all(np.isfinite(a)):
                raise CacheError(f"{name}: malformed cache array {a.shape}")
            self.seen[name] = {k: key.get(k) for k in ("schema", "corrfunc", "hod_pipeline_md5", "estimator")}
            return a[0], a[1]
        if self.mode != "corrfunc":
            raise MissingPrerequisite(f"wp cache entry missing: {npy} (cache_merge mode never recomputes; "
                                      f"produce it with wp_shared.py or set WPNG_WP_SOURCE=corrfunc)")
        t0 = time.time()
        rp, wp = self._corrfunc(pos)
        self.cache.mkdir(parents=True, exist_ok=True)
        key = dict(exp, schema="wpng_v1", estimator="Corrfunc.theory.wp periodic natural, unweighted, output_rpavg",
                   corrfunc=_corrfunc_version())
        mj.write_text(json.dumps({"key": key, "info": {}}, indent=1))           # meta first
        tmp = npy.with_name(npy.name + ".tmp.npy")
        np.save(tmp, np.vstack([rp, wp]))
        os.replace(tmp, npy)
        log(f"  computed {name}: N={len(pos)} {time.time() - t0:.1f}s")
        self.seen[name] = {k: key.get(k) for k in ("schema", "corrfunc", "estimator")}
        return rp, wp

    def _corrfunc(self, pos):
        try:
            from Corrfunc.theory.wp import wp as cf_wp          # same import as hod_pipeline.py
        except ImportError:
            raise MissingPrerequisite("Corrfunc is not importable in this Python (needed only for WPNG_WP_SOURCE=corrfunc)")
        res = cf_wp(C.LBOX, C.PI_MAX, self.nthreads, binfile=C.FINE_EDGES.astype(np.float64),
                    X=pos[:, 0].copy(), Y=pos[:, 1].copy(), Z=pos[:, 2].copy(), output_rpavg=True)
        rp = np.array([r["rpavg"] for r in res], float)
        wp = np.array([r["wp"] for r in res], float)
        if not (np.all(np.isfinite(rp)) and np.all(np.isfinite(wp))):
            raise ValidationError("Corrfunc returned non-finite values")
        return rp, wp

    def coarse(self, name, pos, extra=None, c_fine=None):
        rp_f, wp_f = self.fine(name, pos, extra)
        return fine_to_coarse(rp_f, wp_f, len(pos), c_fine)


def _corrfunc_version():
    try:
        import Corrfunc
        return getattr(Corrfunc, "__version__", "unknown")
    except Exception:
        return "unavailable"


# ----------------------------------------------------------------------------- parameters
def hod_fiducials():
    """Fiducial HOD values from Chetan's hod_utils (same source as gen_var_cat.py)."""
    need_file(C.DERIV_DIR / "hod_utils.py", "hod_utils.py")
    if str(C.DERIV_DIR) not in sys.path:
        sys.path.append(str(C.DERIV_DIR))
    from hod_utils import HODFits_BGS
    d = HODFits_BGS().get_hod_params_dict(-18.0)
    return {k: float(d[k]) for k in ("alpha", "kappa", "sigma", "M1", "Mcut")}


def hod_dtheta(param, frac, fid):
    """
    Total parameter separation theta+ - theta- of the perturbed catalogues (central difference = dy / dtheta).
    gen_var_cat.py: theta+- = theta_fid (1 +- frac) -> linear: 2 frac theta_fid ; masses: the EXACT log10 separation
    log10(1+frac) - log10(1-frac)  (not the first-order 2 frac / ln10 used by Chetan's script: 0.08% at 5%).
    """
    if param in ("logM1", "logMcut"):
        return float(np.log10(1 + frac) - np.log10(1 - frac)), "d/dlog10(M)"
    return float(2 * frac * fid[param]), "d/dtheta (linear)"


def param_fiducials(hod_fid):
    """Fiducial values in C.PARAM_NAMES order, in the Fisher coordinates (As or ln As)."""
    v = np.array([hod_fid["alpha"], hod_fid["kappa"], hod_fid["sigma"], np.log10(hod_fid["M1"]),
                  np.log10(hod_fid["Mcut"]), C.FID_COSMO["Om"], C.FID_COSMO["ns"], C.FID_COSMO["h"],
                  C.FID_COSMO["As"]])
    if C.AS_COORDINATE == "lnAs":
        v[-1] = np.log(v[-1])
    return v


def coord_jacobian_factor(fid_physical_as):
    """d/d(coordinate) = d/dAs * dAs/d(coord): 1 for As, As for ln As (explicit coordinate transformation)."""
    f = np.ones(C.N_PARAMS)
    if C.AS_COORDINATE == "lnAs":
        f[-1] = fid_physical_as
    return f


PARAM_LATEX = {"alpha": r"$\alpha$", "kappa": r"$\kappa$", "sigma": r"$\sigma_{\log M}$", "logM1": r"$\log_{10}M_1$",
               "logMcut": r"$\log_{10}M_{\rm cut}$", "Om": r"$\Omega_m$", "ns": r"$n_s$", "h": r"$h$",
               "As": r"$A_s$", "lnAs": r"$\ln A_s$"}


def coord_names():
    """Names of the Fisher coordinates in C.PARAM_NAMES order ('As' becomes 'lnAs' if C.AS_COORDINATE == 'lnAs')."""
    n = list(C.PARAM_NAMES)
    if C.AS_COORDINATE == "lnAs":
        n[n.index("As")] = "lnAs"
    return n


def coord_labels():
    return [PARAM_LATEX[n] for n in coord_names()]


# ----------------------------------------------------------------------------- provenance / I/O helpers
def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):          # np.floating / np.integer / np.bool_
        return o.item()
    if isinstance(o, Path):
        return str(o)
    return o


def provenance(extra=None, provider=None):
    import astropy
    import scipy
    scripts = {p.name: md5_file(p) for p in sorted(C.HERE.glob("*.py")) + sorted(C.HERE.glob("*.sh"))}
    d = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version.split()[0],
         "numpy": np.__version__, "astropy": astropy.__version__, "scipy": scipy.__version__,
         "corrfunc_importable": _corrfunc_version(), "wp_source": C.WP_SOURCE, "lbox": C.LBOX, "pi_max": C.PI_MAX,
         "njn": C.NJN, "fine_edges": C.FINE_EDGES, "rp_edges": C.RP_EDGES, "fine_per_coarse": C.FINE_PER_COARSE,
         "hod_steps": C.HOD_STEPS, "hod_step_primary": C.HOD_STEP_PRIMARY, "cosmo_delta_abs": C.COSMO_DELTA,
         "cosmo_delta_rel": C.COSMO_DELTA_REL, "fid_cosmo": C.FID_COSMO, "as_coordinate": C.AS_COORDINATE,
         "paths": {"repo_root": C.REPO_ROOT, "mask": C.JK_FILE, "cache": C.CACHE_DIR, "out": C.OUT_DIR},
         "script_md5": scripts,
         "mask_file_md5": md5_file(C.JK_FILE) if C.JK_FILE.is_file() else None,
         "wp_shared_md5": md5_file(C.WP_SHARED_PY) if C.WP_SHARED_PY.is_file() else None}
    if provider is not None:
        seen = {json.dumps(v, sort_keys=True) for v in provider.seen.values()}
        d["wp_cache_entry_provenance"] = [json.loads(s) for s in sorted(seen)]
        d["wp_cache_entries_used"] = len(provider.seen)
    d.update(extra or {})
    return to_jsonable(d)


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(to_jsonable(obj), indent=1))


def refuse_overwrite(paths, overwrite):
    """Explicit overwrite behaviour: existing outputs are never replaced unless --overwrite is given."""
    existing = [str(p) for p in paths if Path(p).exists()]
    if existing and not overwrite:
        raise ValidationError("refusing to overwrite existing output(s):\n   " + "\n   ".join(existing)
                              + "\n   (pass --overwrite, or choose another WPNG_OUT)")


def out_dir(smoke):
    d = C.SMOKE_DIR if smoke else C.OUT_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def guarded_main(fn):
    """Uniform error categories + exit codes: 0 ok, 1 validation failure, 2 missing prerequisite, 3 implementation error."""
    try:
        rc = fn()
        sys.exit(rc or 0)
    except MissingPrerequisite as e:
        print(f"\n[MISSING PREREQUISITE] {e}", file=sys.stderr)
        sys.exit(2)
    except (ValidationError, CacheError) as e:
        print(f"\n[VALIDATION / CACHE FAILURE] {e}", file=sys.stderr)
        sys.exit(1)
    except FileNotFoundError as e:
        print(f"\n[MISSING PREREQUISITE] {e}", file=sys.stderr)
        sys.exit(2)
    except Exception:
        traceback.print_exc()
        print("\n[IMPLEMENTATION ERROR] unexpected exception (traceback above): this is a defect, not a missing input",
              file=sys.stderr)
        sys.exit(3)
