"""
02_compute_wp_derivatives.py — central finite-difference derivatives dw_p/dtheta for the 9 parameters.

    python 02_compute_wp_derivatives.py [--smoke] [--overwrite] [--nthreads N]

Derivative coordinates (physical; never rescaled here):
    alpha, kappa, sigma : d/dtheta                       dtheta = 2 f theta_fid        (gen_var_cat.py: theta+- = theta_fid(1+-f))
    logM1, logMcut      : d/dlog10(M)                    dtheta = log10(1+f) - log10(1-f)   (EXACT log separation)
    Om, ns, h, As       : d/dtheta (absolute central difference), dtheta = 2*delta, delta = config.COSMO_DELTA

BOTH HOD steps (5% and 2.5%) are computed; plus/minus w_p, the steps and the galaxy counts are saved so that stability
can be inspected. Cosmology has a single step in the repository, so its stability cannot be assessed.

Writes (never overwrites without --overwrite):
    {OUT}/02_wp_derivatives.npz            keys  dwp__{param}__{5|2_5|cosmo}, wp_plus__*, wp_minus__*, dtheta__*, n_plus__*, ...
    {OUT}/02_derivative_diagnostics.json   5% vs 2.5% disagreement, sign flips, S/N vs jackknife error, flags
"""
import argparse

import numpy as np

import config as C
import wpng_core as K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="alpha + Om only, 5% step")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--nthreads", type=int, default=C.NTHREADS)
    a = ap.parse_args()

    out = K.out_dir(a.smoke)
    f_out, f_diag = out / "02_wp_derivatives.npz", out / "02_derivative_diagnostics.json"
    K.refuse_overwrite([f_out, f_diag], a.overwrite)

    hod_fid = K.hod_fiducials()
    K.log("fiducial HOD: " + ", ".join(f"{k}={v:.6g}" for k, v in hod_fid.items()))
    prov = K.WpProvider(a.nthreads)
    data, rp = {}, None

    def pair(name_p, extra_p, cen_p, sat_p, name_m, extra_m, cen_m, sat_m, key, dtheta):
        nonlocal rp
        pos_p, pos_m = K.load_positions(cen_p, sat_p), K.load_positions(cen_m, sat_m)
        rp, wp_p = prov.coarse(name_p, pos_p, extra_p)
        _, wp_m = prov.coarse(name_m, pos_m, extra_m)
        data[f"wp_plus__{key}"], data[f"wp_minus__{key}"] = wp_p, wp_m
        data[f"dwp__{key}"] = (wp_p - wp_m) / dtheta
        data[f"dtheta__{key}"] = dtheta
        data[f"n_plus__{key}"], data[f"n_minus__{key}"] = len(pos_p), len(pos_m)
        return data[f"dwp__{key}"]

    K.log("-- HOD derivatives --")
    for tag, frac in ({"5": C.HOD_STEPS["5"]} if a.smoke else C.HOD_STEPS).items():
        for p in (["alpha"] if a.smoke else C.HOD_PARAMS):
            dtheta, kind = K.hod_dtheta(p, frac, hod_fid)
            np_, ep, cp, sp = K.hod_job(p, "plus", tag)
            nm_, em, cm, sm = K.hod_job(p, "minus", tag)
            d = pair(np_, ep, cp, sp, nm_, em, cm, sm, f"{p}__{tag}", dtheta)
            K.log(f"  {p:8s} ±{100 * frac:g}%  {kind:20s} dtheta={dtheta:.6g}  N+={data[f'n_plus__{p}__{tag}']} "
                  f"N-={data[f'n_minus__{p}__{tag}']}  |dwp| max {np.abs(d).max():.4g}")
        data[f"step__{tag}"] = frac

    K.log("-- cosmology derivatives (absolute steps from config.COSMO_DELTA; [CONFIRM] against the simulations) --")
    for p in (["Om"] if a.smoke else C.COSMO_PARAMS):
        dtheta = 2 * C.COSMO_DELTA[p]
        np_, ep, cp, sp = K.cosmo_job(p, "plus")
        nm_, em, cm, sm = K.cosmo_job(p, "minus")
        d = pair(np_, ep, cp, sp, nm_, em, cm, sm, f"{p}__cosmo", dtheta)
        K.log(f"  {p:3s} delta={C.COSMO_DELTA[p]:.6g} ({100 * C.COSMO_DELTA_REL[p]:.2f}% of fid)  "
              f"N+={data[f'n_plus__{p}__cosmo']} N-={data[f'n_minus__{p}__cosmo']}  |dwp| max {np.abs(d).max():.4g}")

    data["rp"], data["rp_edges"] = rp, C.RP_EDGES
    data["param_names"] = np.array(C.PARAM_NAMES)
    np.savez(f_out, **data)
    K.log(f"saved {f_out.name}")

    # ---------------------------------------------------------------- stability diagnostics (flags, not verdicts)
    err = None
    jk = out / "01_wp_jackknife.npz"
    if jk.is_file():
        err = np.load(jk)["err_wp"]
    rows = []
    for p in (["alpha"] if a.smoke else C.HOD_PARAMS):
        row = {"param": p}
        if not a.smoke:
            D5, D25 = data[f"dwp__{p}__5"], data[f"dwp__{p}__2_5"]
            n5, n25 = np.linalg.norm(D5), np.linalg.norm(D25)
            rel = float(np.linalg.norm(D5 - D25) / max(n5, n25, 1e-300))
            nz = (D5 != 0) & (D25 != 0)
            flips = float(np.mean(np.sign(D5[nz]) != np.sign(D25[nz]))) if nz.any() else float("nan")
            row.update(rel_diff_5_vs_2p5=rel, sign_flip_fraction=flips,
                       flag=("UNSTABLE" if (rel > C.DERIV_REL_UNSTABLE or flips > C.DERIV_FLIP_UNSTABLE)
                             else "CHECK" if rel > C.DERIV_REL_CHECK else "ok"))
        if err is not None:
            row["max_abs_wp_plus_minus_over_jk_err_5pc"] = float(np.max(np.abs(
                data[f"wp_plus__{p}__5"] - data[f"wp_minus__{p}__5"]) / err))
        rows.append(row)
    for p in (["Om"] if a.smoke else C.COSMO_PARAMS):
        row = {"param": p, "flag": "single-step (stability not assessable)"}
        if err is not None:
            row["max_abs_wp_plus_minus_over_jk_err"] = float(np.max(np.abs(
                data[f"wp_plus__{p}__cosmo"] - data[f"wp_minus__{p}__cosmo"]) / err))
        rows.append(row)
    K.write_json(f_diag, {"rows": rows, "thresholds": {"check": C.DERIV_REL_CHECK, "unstable": C.DERIV_REL_UNSTABLE,
                                                     "sign_flip_unstable": C.DERIV_FLIP_UNSTABLE},
                          "note": "heuristic flags; a flag is a question about the derivative, not a verdict",
                          "provenance": K.provenance(provider=prov)})
    K.log("derivative stability (heuristic flags):")
    for r in rows:
        K.log("   " + "  ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    K.log("Next: python 03_compute_ng_stats.py")
    return 0


if __name__ == "__main__":
    K.guarded_main(main)
