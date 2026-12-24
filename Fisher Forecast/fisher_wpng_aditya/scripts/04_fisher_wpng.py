"""
04_fisher_wpng.py — Fisher matrix for D = [w_p(r_p), n_g] from the outputs of stages 01-03. No pair counting.

    python 04_fisher_wpng.py [--hod-step 5|2_5] [--estimator corrected|raw] [--cross-cov full|zero]
                             [--hartlap apply|none] [--no-variants] [--overwrite]
    python 04_fisher_wpng.py --selftest        # pure-NumPy check of the Fisher machinery (reads/writes nothing)

Reads  {OUT}/01_wp_jackknife.npz   matched delete-one realizations wp_raw / wp_corrected  (N_JK, N_RP)
       {OUT}/02_wp_derivatives.npz dwp__{param}__{5|2_5|cosmo}, dtheta__*, n_plus__*, n_minus__*
       {OUT}/03_ng_stats.npz       ng_jk (N_JK,) in the SAME region order, dng__{param}__{tag}
       {OUT}/02_derivative_diagnostics.json   (optional: stability flags)
Writes {OUT}/04_fisher_wpng.npz, 04_fisher_report.json, 04_fisher_summary.txt   (never overwrites without --overwrite)

Method
  d^(k) = [wp_1^(k) .. wp_N^(k), n_g^(k)]        matched jackknife realizations (region k removed), N_JK = 100
  C     = (N-1)/N sum_k (d^(k)-mean)(d^(k)-mean)^T   FULL joint covariance, cross-covariance included (CROSS_COV='zero' is an
                                                      explicit, reported approximation)
  F_ab  = (dd/dtheta_a)^T P (dd/dtheta_b),  P = h C^-1,  h = Hartlap factor (N-p-2)/(N-1) if --hartlap apply, else 1
  Coordinates: theta = (alpha, kappa, sigma, log10 M1, log10 Mcut, Om, ns, h, As|lnAs). Derivatives from stage 02 are with
  respect to these PHYSICAL coordinates already (log10 M for masses); the only transformation is dAs -> dlnAs = As dAs when
  config.AS_COORDINATE == 'lnAs'. NO multiplication by fiducial values anywhere in the Jacobian.
  Numerical column scaling theta = S theta_s (S = config.param_scale) is used ONLY to condition the eigen-decomposition and
  is undone exactly:  F = S^-1 F_s S^-1,  Cov(theta) = S F_s^-1 S.

Hartlap (policy, please confirm): the factor is derived for the inverse of a sample covariance of n independent Gaussian
vectors. Jackknife realizations are neither independent nor Gaussian, and 100 column regions of a periodic box are correlated
at large scales, so the factor is an APPROXIMATE de-biasing of C^-1 (here p=16, h~0.83: sigma changes by 1/sqrt(h) ~ 10%).
Both choices are always evaluated and reported (variants table); the Percival/Dodelson-Schneider inflation of the parameter
variance is NOT applied.

Inversion policy: no pseudo-inverse cutoff chosen to produce finite errors. The numerical rank uses the rounding-error
tolerance 10 p eps lambda_max only. If F is rank deficient, Cov(theta) is not formed (NaN); a parameter gets a finite
marginal sigma only if it has exactly zero weight in the null space, otherwise sigma = inf. Weak (but resolvable) parameters
are flagged, never hidden.
"""
import argparse

import numpy as np

import config as C
import wpng_core as K

EPS = np.finfo(float).eps


# ----------------------------------------------------------------------------- loading + consistency
def load_npz(path, what):
    K.need_file(path, what)
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def getk(d, key, what):
    if key not in d:
        raise K.MissingPrerequisite(f"{what}: key '{key}' not found (stage not run with the full parameter set? "
                                    f"smoke outputs live in the smoke/ sub-directory and are never used here)")
    return d[key]


def check_consistency(jk, dv, ng, est):
    """Everything that must agree between stages 01, 02, 03 for the joint covariance and Jacobian to be meaningful."""
    nrp = C.N_RP_BINS
    for lab, d in (("01", jk), ("02", dv)):
        if not np.allclose(getk(d, "rp_edges", lab), C.RP_EDGES, rtol=1e-12, atol=0):
            raise K.ValidationError(f"stage {lab} rp_edges differ from config.RP_EDGES: outputs from a different binning")
    if not np.allclose(getk(jk, "fine_edges", "01"), C.FINE_EDGES, rtol=1e-12, atol=0):
        raise K.ValidationError("stage 01 fine_edges differ from config.FINE_EDGES")
    W = getk(jk, f"wp_{est}", "01")
    if W.shape != (C.NJN, nrp):
        raise K.ValidationError(f"wp_{est} has shape {W.shape}, expected ({C.NJN}, {nrp}) (smoke output or wrong binning?)")
    if ng["ng_jk"].shape != (C.NJN,):
        raise K.ValidationError(f"ng_jk has shape {ng['ng_jk'].shape}, expected ({C.NJN},)")
    ref = np.arange(C.NJN)
    for lab, d in (("01", jk), ("03", ng)):
        if not np.array_equal(getk(d, "regions", lab), ref):
            raise K.ValidationError(f"stage {lab} region order is not 0..{C.NJN - 1}: realizations are not matched")
    if not np.array_equal(jk["counts_removed"], ng["counts_removed"]):
        raise K.ValidationError("per-region galaxy counts differ between stages 01 and 03: different mask/catalogue")
    if int(jk["n_gal"]) != int(ng["n_gal"]) or int(ng["n_gal"]) != C.EXPECTED_NGAL:
        raise K.ValidationError(f"galaxy counts inconsistent: 01={int(jk['n_gal'])} 03={int(ng['n_gal'])} "
                                f"expected {C.EXPECTED_NGAL}")
    if [str(x) for x in getk(dv, "param_names", "02")] != list(C.PARAM_NAMES):
        raise K.ValidationError(f"stage 02 parameter order {list(dv['param_names'])} != config {C.PARAM_NAMES}")
    if str(jk["primary"]) != C.WP_ESTIMATOR:
        K.log(f"NOTE: stage 01 primary estimator was '{str(jk['primary'])}'; this stage uses '{est}' (explicit choice)")


def deriv_key(p, tag):
    return f"{p}__{tag}" if p in C.HOD_PARAMS else f"{p}__cosmo"


def verify_steps(dv, hod_fid, tag):
    """The finite-difference separation stored by stage 02 must equal the one implied by config / the generator."""
    f = C.HOD_STEPS[tag]
    for p in C.PARAM_NAMES:
        got = float(getk(dv, f"dtheta__{deriv_key(p, tag)}", "02"))
        if p in C.COSMO_PARAMS:
            exp = 2 * C.COSMO_DELTA[p]
        else:
            exp = K.hod_dtheta(p, f, hod_fid)[0]
        if not np.isclose(got, exp, rtol=1e-12, atol=0):
            raise K.ValidationError(f"{p}: stored dtheta {got:.8g} != expected {exp:.8g}")


def build_jacobian(dv, ng, tag):
    """D (N_RP+1, 9) in the Fisher coordinates; row N_RP is n_g. Cross-checks dn_g between stages 02 (counts) and 03."""
    nrp = C.N_RP_BINS
    D = np.zeros((nrp + 1, C.N_PARAMS))
    shot = {}
    for j, p in enumerate(C.PARAM_NAMES):
        key = deriv_key(p, tag)
        dw = getk(dv, f"dwp__{key}", "02")
        if dw.shape != (nrp,):
            raise K.ValidationError(f"dwp__{key} has shape {dw.shape}, expected ({nrp},)")
        D[:nrp, j] = dw
        D[nrp, j] = float(getk(ng, f"dng__{key}", "03"))
        npl, nmi = float(dv[f"n_plus__{key}"]), float(dv[f"n_minus__{key}"])
        d2 = (npl - nmi) / (C.VBOX * float(dv[f"dtheta__{key}"]))
        if not np.isclose(D[nrp, j], d2, rtol=1e-10, atol=0):
            raise K.ValidationError(f"dn_g/d{p}: stage 03 value {D[nrp, j]:.6e} != stage 02 counts {d2:.6e}")
        shot[p] = float(abs(npl - nmi) / np.sqrt(npl + nmi))      # |N+ - N-| in units of sqrt(N+ + N-)
    if not np.all(np.isfinite(D)):
        raise K.ValidationError("non-finite entries in the Jacobian")
    D = D * K.coord_jacobian_factor(C.FID_COSMO["As"])             # explicit As -> ln As transformation (1 if 'As')
    return D, shot


# ----------------------------------------------------------------------------- covariance, precision, Fisher
def joint_covariance(W_wp, ng_jk, cross):
    W = np.column_stack([W_wp, ng_jk])
    mean, cov, corr, err, rep = K.jk_stats(W, "joint wp+ng")
    if cross == "zero":
        n = W_wp.shape[1]
        cov = cov.copy()
        cov[:n, n:] = 0.0
        cov[n:, :n] = 0.0
        cov, rep = K.check_covariance(cov, W.shape[0], "joint, cross-cov zeroed")
    return cov, rep


def precision(cov, n_real, hartlap):
    """P = h C^-1 via the correlation matrix (wp [length] and n_g [h^3/Mpc^3] differ by many orders of magnitude)."""
    p = cov.shape[0]
    err = np.sqrt(np.diag(cov))
    R = cov / np.outer(err, err)
    w, V = np.linalg.eigh(R)
    P = ((V / w) @ V.T) / np.outer(err, err)
    resid = float(np.abs(P @ cov - np.eye(p)).max())
    if resid > 1e-6:
        raise K.ValidationError(f"C^-1 failed the C^-1 C = I check (max residual {resid:.2e}): covariance too ill-conditioned")
    h = (n_real - p - 2) / (n_real - 1) if hartlap == "apply" else 1.0
    if h <= 0:
        raise K.ValidationError(f"Hartlap factor {h:.3f} <= 0")
    return h * P, float(h), resid


def analyse_fisher(Fs, scale):
    """
    Eigen-analysis of the Fisher matrix. Returns dict (Fisher-coordinate units).
      * Rank and inversion use the UNIT-DIAGONAL form F_n = F_s / (d d^T), d = sqrt(diag F_s) (Jacobi scaling): the rank
        decision then does not depend on the units of the parameters. Undone exactly: F_s^-1 = F_n^-1 / (d d^T).
      * The eigenmodes REPORTED (eval/evec) are those of F_s in parameter-scale coordinates (sigma_mode = 1/sqrt(lambda) in
        units of config.param_scale), which is the physically interpretable view of weak directions.
    """
    p = Fs.shape[0]
    Fs = 0.5 * (Fs + Fs.T)
    w, V = np.linalg.eigh(Fs)
    w, V = w[::-1], V[:, ::-1]                                    # descending (scaled coordinates, for reporting)
    dg = np.diag(Fs)
    d = np.sqrt(np.where(dg > 0, dg, 1.0))
    Fn = Fs / np.outer(d, d)
    wn, Vn = np.linalg.eigh(Fn)
    wn, Vn = wn[::-1], Vn[:, ::-1]
    tol = C.RANK_TOL_FACTOR * p * EPS * wn[0]
    if wn[-1] < -tol:
        raise K.ValidationError(f"Fisher matrix has a materially negative eigenvalue {wn[-1]:.3e} (tol {tol:.3e})")
    null = wn <= tol
    rank = int((~null).sum())
    nullw = (Vn[:, null] ** 2).sum(1) if null.any() else np.zeros(p)
    nullw = np.where(dg > 0, nullw, 1.0)                          # a parameter with zero sensitivity is entirely null
    res = dict(eval=w, evec=V, eval_norm=wn, evec_norm=Vn, rank=rank, tol=float(tol), null_weight=nullw,
               cond=float(wn[0] / wn[-1]) if wn[-1] > tol else float("inf"),
               cond_scaled=float(w[0] / w[-1]) if w[-1] > 0 else float("inf"),
               sigma_cond=np.where(dg > 0, scale / np.sqrt(np.where(dg > 0, dg, 1.0)), np.inf))
    if rank == p:
        Cs = ((Vn / wn) @ Vn.T) / np.outer(d, d)
        Cs = 0.5 * (Cs + Cs.T)
        res.update(status="OK", cov_theta=Cs * np.outer(scale, scale), sigma=np.sqrt(np.diag(Cs)) * scale)
    else:
        Vk = Vn[:, ~null]
        Cp = ((Vk / wn[~null]) @ Vk.T) / np.outer(d, d)
        sig = np.where(nullw < 1e-10, np.sqrt(np.clip(np.diag(Cp), 0, None)), np.inf) * scale
        res.update(status="SINGULAR", cov_theta=np.full((p, p), np.nan), sigma=sig)
    res["weak"] = ~(res["sigma"] / scale <= C.WEAK_SIGMA_OVER_SCALE)     # inf/NaN count as weak
    res["F_scaled"] = Fs
    res["F"] = Fs / np.outer(scale, scale)
    return res


def fisher_from(D, cov, n_real, hartlap, scale, keep=None):
    P, h, resid = precision(cov, n_real, hartlap)
    Ds = D * scale
    if keep is not None:                                          # fixed parameters: sub-block of F (conditional on fiducial)
        Ds = Ds[:, keep]
        scale = scale[keep]
    res = analyse_fisher(Ds.T @ P @ Ds, scale)
    res.update(hartlap=h, inv_resid=resid)
    return res


# ----------------------------------------------------------------------------- self-test (no I/O)
def selftest():
    rng = np.random.default_rng(12345)
    nd, p, n = 16, C.N_PARAMS, C.NJN
    scale = np.array([1.0, 1e-4, 0.07, 1.0, 1.0, 0.31, 0.96, 0.67, 2.1e-9])
    D = rng.normal(size=(nd, p)) / scale
    W = rng.normal(size=(n, nd)) @ rng.normal(size=(nd, nd))
    _, cov, _, _, _ = K.jk_stats(W, "selftest")
    ok = True

    def rep(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")

    Fd = D.T @ np.linalg.inv(cov) @ D
    sd = np.sqrt(np.diag(np.linalg.inv(Fd)))
    r = fisher_from(D, cov, n, "none", scale)
    rep("scaled/eigen path == direct inverse", np.allclose(r["sigma"], sd, rtol=1e-8), f"max rel {np.abs(r['sigma'] / sd - 1).max():.1e}")
    rep("F unscaled == D^T C^-1 D", np.allclose(r["F"], Fd, rtol=1e-8))
    rep("cov_theta == F^-1", np.allclose(r["cov_theta"], np.linalg.inv(Fd), rtol=1e-6, atol=0))
    rh = fisher_from(D, cov, n, "apply", scale)
    rep("Hartlap rescales sigma by 1/sqrt(h)", np.allclose(rh["sigma"], r["sigma"] / np.sqrt(rh["hartlap"]), rtol=1e-10),
        f"h={rh['hartlap']:.4f}")
    D2 = D.copy()
    D2[:, -1] *= C.FID_COSMO["As"]
    r2 = fisher_from(D2, cov, n, "none", scale * np.r_[np.ones(p - 1), 1 / C.FID_COSMO["As"]])
    rep("ln As transformation: sigma(lnAs) == sigma(As)/As", np.isclose(r2["sigma"][-1], r["sigma"][-1] / C.FID_COSMO["As"], rtol=1e-8))
    Db = D.copy()
    Db[:, 1] = 2.0 * Db[:, 0]                                      # exactly degenerate pair of parameters
    rb = fisher_from(Db, cov, n, "none", scale)
    rep("degenerate parameters -> SINGULAR, no covariance", rb["status"] == "SINGULAR" and np.isnan(rb["cov_theta"]).all())
    rep("degenerate parameters get sigma = inf, others finite",
        np.isinf(rb["sigma"][:2]).all() and np.isfinite(rb["sigma"][2:]).all())
    rf = fisher_from(D, cov, n, "none", scale, keep=np.arange(2, p))
    rep("fixing parameters shrinks marginal sigma", np.all(rf["sigma"] <= r["sigma"][2:] * (1 + 1e-10)))
    print("SELFTEST: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hod-step", choices=list(C.HOD_STEPS), default=C.HOD_STEP_PRIMARY)
    ap.add_argument("--estimator", choices=["corrected", "raw"], default=C.WP_ESTIMATOR)
    ap.add_argument("--cross-cov", choices=["full", "zero"], default=C.CROSS_COV)
    ap.add_argument("--hartlap", choices=["apply", "none"], default=C.HARTLAP)
    ap.add_argument("--no-variants", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()

    out = K.out_dir(False)
    f_npz, f_rep, f_txt = out / "04_fisher_wpng.npz", out / "04_fisher_report.json", out / "04_fisher_summary.txt"
    K.refuse_overwrite([f_npz, f_rep, f_txt], a.overwrite)

    jk = load_npz(out / "01_wp_jackknife.npz", "stage 01 output (run 01_compute_wp_jackknife.py)")
    dv = load_npz(out / "02_wp_derivatives.npz", "stage 02 output (run 02_compute_wp_derivatives.py)")
    ng = load_npz(out / "03_ng_stats.npz", "stage 03 output (run 03_compute_ng_stats.py)")
    check_consistency(jk, dv, ng, a.estimator)
    tag, nrp = a.hod_step, C.N_RP_BINS

    hod_fid = K.hod_fiducials()
    fid = K.param_fiducials(hod_fid)
    scale = C.param_scale(fid)
    names, labels = K.coord_names(), K.coord_labels()
    verify_steps(dv, hod_fid, tag)

    D, shot = build_jacobian(dv, ng, tag)
    W_wp = jk[f"wp_{a.estimator}"]
    cov, crep = joint_covariance(W_wp, ng["ng_jk"], a.cross_cov)
    # integration checks: the joint covariance must contain the stage-01 wp covariance and the stage-03 n_g variance
    if a.cross_cov == "full":
        c01 = jk[f"cov_{a.estimator}"]
        if not np.allclose(cov[:nrp, :nrp], c01, rtol=1e-9, atol=0):
            raise K.ValidationError("wp block of the joint covariance != stage-01 covariance")
        if not np.isclose(cov[nrp, nrp], float(ng["var_jk"]), rtol=1e-9, atol=0):
            raise K.ValidationError("n_g variance in the joint covariance != stage-03 var_jk")
    r_cross = cov[:nrp, nrp] / np.sqrt(np.diag(cov)[:nrp] * cov[nrp, nrp])
    K.log(f"joint covariance {cov.shape}: cond(R)={crep['cond_corr']:.3e}, rank {crep['rank']}/{crep['dim']}, Hartlap(nominal)="
          f"{crep['hartlap_nominal']:.3f}; cross-correlation r(wp_i, n_g) in [{r_cross.min():+.3f}, {r_cross.max():+.3f}]")

    n_real = C.NJN
    res = fisher_from(D, cov, n_real, a.hartlap, scale)

    # ---- derivative flags (stage 02) ----
    flags = {}
    dj = out / "02_derivative_diagnostics.json"
    if dj.is_file():
        import json
        flags = {r["param"]: str(r.get("flag", "")) for r in json.loads(dj.read_text()).get("rows", [])}
    unstable = [p for p in C.HOD_PARAMS if flags.get(p, "").upper() == "UNSTABLE"]

    # ---- variants ----
    variants = {}
    if not a.no_variants:
        def run(name, fn):
            try:
                r = fn()
                variants[name] = dict(status=r["status"], rank=r["rank"], cond=r["cond"], sigma=r["sigma"].tolist())
            except (K.ValidationError, K.MissingPrerequisite, KeyError) as e:
                variants[name] = dict(error=str(e))
        run(f"hartlap={'none' if a.hartlap == 'apply' else 'apply'}",
            lambda: fisher_from(D, cov, n_real, "none" if a.hartlap == "apply" else "apply", scale))
        if a.cross_cov == "full":
            def zc():
                c0, _ = joint_covariance(W_wp, ng["ng_jk"], "zero")
                return fisher_from(D, c0, n_real, a.hartlap, scale)
            run("cross_cov=zero", zc)
        run("wp_only", lambda: fisher_from(D[:nrp], cov[:nrp, :nrp], n_real, a.hartlap, scale))
        other = [t for t in C.HOD_STEPS if t != tag][0]
        def other_step():
            D_o, _ = build_jacobian(dv, ng, other)
            return fisher_from(D_o, cov, n_real, a.hartlap, scale)
        run(f"hod_step={other}", other_step)
        if unstable:
            keep = np.array([i for i, p in enumerate(C.PARAM_NAMES) if p not in unstable])
            r = None
            try:
                r = fisher_from(D, cov, n_real, a.hartlap, scale, keep=keep)
                sig = np.full(C.N_PARAMS, np.nan)
                sig[keep] = r["sigma"]
                variants[f"fix_unstable({','.join(unstable)})"] = dict(status=r["status"], rank=r["rank"], cond=r["cond"],
                                                                      sigma=sig.tolist())
            except K.ValidationError as e:
                variants["fix_unstable"] = dict(error=str(e))

    # ---- report ----
    L = ["Fisher forecast: w_p(r_p) + n_g   [NOT FINAL until the [CONFIRM] items below are resolved]", "=" * 78,
         f"status {res['status']}   rank {res['rank']}/{C.N_PARAMS}   cond(F, unit-diagonal) {res['cond']:.3e}   cond(F_s) {res['cond_scaled']:.3e}   rank tol {res['tol']:.2e}",
         f"data vector: {nrp} w_p bins ({C.RP_MIN:.3f}-{C.RP_MAX:.3f} Mpc/h, pimax {C.PI_MAX}) + n_g ; N_JK={n_real}; "
         f"estimator={a.estimator}; cross-cov={a.cross_cov}; Hartlap={a.hartlap} (h={res['hartlap']:.4f}); HOD step ±{100 * C.HOD_STEPS[tag]:g}%; "
         f"As coordinate={C.AS_COORDINATE}; wp source={C.WP_SOURCE}", "",
         f"{'param':8s} {'fiducial':>12s} {'sigma_marg':>12s} {'sigma/scale':>11s} {'sigma_cond':>12s} {'|dN|/sqrt(N)':>12s}  notes"]
    for j, p in enumerate(C.PARAM_NAMES):
        notes = []
        if res["weak"][j]:
            notes.append("WEAK (sigma > %.3g x scale)" % C.WEAK_SIGMA_OVER_SCALE)
        if flags.get(p, "").upper() in ("UNSTABLE", "CHECK"):
            notes.append(f"derivative {flags[p].upper()} (5% vs 2.5%)")
        if p in C.COSMO_PARAMS:
            notes.append("single step; delta [CONFIRM]")
        if shot[p] < 3:
            notes.append("dn_g/dtheta within 3 sqrt(N+ + N-) (catalogue-pair noise scale)")
        s = res["sigma"][j]
        L.append(f"{names[j]:8s} {fid[j]:12.5g} {s:12.4e} {s / scale[j]:11.3g} {res['sigma_cond'][j]:12.4e} {shot[p]:12.2f}  " + "; ".join(notes))
    L += ["", "eigenvalues of the scaled Fisher matrix (descending); sigma_mode = 1/sqrt(lambda) in units of the parameter scale"]
    for i, (w, v) in enumerate(zip(res["eval"], res["evec"].T)):
        top = np.argsort(np.abs(v))[::-1][:3]
        comp = " + ".join(f"{v[t]:+.2f}*{names[t]}" for t in top)
        sm = 1 / np.sqrt(w) if w > 0 else float("inf")
        L.append(f"  {i + 1}: {w:11.4e}  sigma_mode {sm:10.3g}  {comp}" + ("  <-- WEAK" if sm > C.WEAK_SIGMA_OVER_SCALE else ""))
    if res["cond"] > C.COND_WARN:
        L.append(f"\nWARNING: cond(F, unit-diagonal) = {res['cond']:.2e} > config.COND_WARN = {C.COND_WARN:.0e}: the marginal errors are "
                 f"numerically fragile (near-degenerate parameter combinations); do not quote them without the variants table.")
    if res["status"] != "OK":
        L.append("\nF is rank deficient: NO parameter covariance and NO contours are produced. sigma = inf means the parameter has weight in the null space.")
    if variants:
        L += ["", "sigma_marg variants (same Fisher coordinates)"]
        L.append(f"  {'variant':36s} " + " ".join(f"{n:>10s}" for n in names))
        L.append(f"  {'PRIMARY':36s} " + " ".join(f"{s:10.3e}" for s in res["sigma"]))
        for k, v in variants.items():
            L.append(f"  {k:36s} " + (" ".join(f"{s:10.3e}" for s in v["sigma"]) if "sigma" in v else f"ERROR {v['error']}"))
    L += ["", "[CONFIRM] / caveats: cosmology steps (config.COSMO_DELTA) unverified against the var_X simulations; n_g and w_p derivatives come "
          "from distinct stochastic catalogue realizations; jackknife columns (20 Mpc/h wide) cannot capture modes larger than the region; "
          "covariance is for a single 200 Mpc/h box (forecast errors scale with survey volume); Hartlap approximate; Gaussian-likelihood Fisher "
          "approximation; HOD parameters are defined at M_r=-18 only."]
    print("\n".join(L))
    f_txt.write_text("\n".join(L) + "\n")

    np.savez(f_npz, param_names=np.array(names), param_labels_latex=np.array(labels), fiducial=fid, scale=scale, D=D,
             data_labels=np.array([f"wp[{x:.3g}]" for x in C.RP_CENTS] + ["n_g"]), rp_edges=C.RP_EDGES, rp=C.RP_CENTS,
             joint_cov=cov, joint_corr=cov / np.outer(np.sqrt(np.diag(cov)), np.sqrt(np.diag(cov))),
             hartlap_factor=res["hartlap"], hartlap_mode=a.hartlap, cross_cov=a.cross_cov, estimator=a.estimator,
             hod_step=tag, n_realizations=n_real, F=res["F"], F_scaled=res["F_scaled"], eval_F_scaled=res["eval"],
             evec_F_scaled=res["evec"], eval_F_norm=res["eval_norm"], rank_tol_norm=res["tol"], cond_scaled=res["cond_scaled"],
             rank=res["rank"], cond=res["cond"], status=res["status"], cov_theta=res["cov_theta"],
             corr_theta=(res["cov_theta"] / np.outer(res["sigma"], res["sigma"]) if res["status"] == "OK" else res["cov_theta"]),
             sigma_marg=res["sigma"], sigma_cond=res["sigma_cond"], null_weight=res["null_weight"], weak=res["weak"],
             deriv_flags=np.array([flags.get(p, "") for p in C.PARAM_NAMES]))
    K.write_json(f_rep, {"status": res["status"], "rank": res["rank"], "cond_F_unit_diagonal": res["cond"], "cond_F_scaled": res["cond_scaled"], "eigenvalues": res["eval"],
                         "sigma_marg": dict(zip(names, res["sigma"])), "fiducial": dict(zip(names, fid)),
                         "weak": dict(zip(names, res["weak"])), "deriv_flags": flags, "variants": variants,
                         "joint_cov_report": crep, "inverse_residual": res["inv_resid"], "hartlap": res["hartlap"],
                         "cross_corr_wp_ng": r_cross, "dng_shot_ratio": shot,
                         "options": vars(a), "provenance": K.provenance()})
    K.log(f"saved {f_npz.name}, {f_rep.name}, {f_txt.name}\nNext: python 05_corner_plot.py")
    return 0


if __name__ == "__main__":
    K.guarded_main(main)
