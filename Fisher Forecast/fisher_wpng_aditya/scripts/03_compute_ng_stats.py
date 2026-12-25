"""
03_compute_ng_stats.py — number density n_g, its delete-one jackknife realizations (same region order as w_p),
and dn_g/dtheta for the 9 parameters at BOTH HOD steps.

    python 03_compute_ng_stats.py [--smoke] [--overwrite]

    n_g = N_g / V,  V = Lbox^3                                       (fiducial count verified: 246,686 + 93,046 = 339,732)
    n_g^(k) = (N - N_k) / V_retained,  V_retained = V (1 - 1/N_JK)    (regions are equal-volume a x a x L columns: verified
                                                                       by the strict mask check in wpng_core.load_mask)
    Var_JK  = (N_JK-1)/N_JK sum_k (n_g^(k) - mean)^2                  [sample variance + shot noise]
    Var_Poisson = n_g / V                                             [shot noise only; for comparison]
    dn_g/dtheta = (N+ - N-) / (V dtheta)   with the SAME dtheta as the w_p derivatives (wpng_core.hod_dtheta, COSMO_DELTA)

The cross-covariance with w_p is NOT assumed zero: the realizations are saved in the w_p region order so that script 04
builds the full joint covariance.

Writes {OUT}/03_ng_stats.npz and {OUT}/03_report.json  (never overwrites without --overwrite).
"""
import argparse

import numpy as np

import config as C
import wpng_core as K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    out = K.out_dir(a.smoke)
    f_out, f_rep = out / "03_ng_stats.npz", out / "03_report.json"
    K.refuse_overwrite([f_out, f_rep], a.overwrite)

    pos, n_c, n_s = K.load_fiducial()
    reg, counts = K.load_mask(pos)                       # validated: labels 0..99, equal-volume columns, same galaxies
    n_gal = len(pos)
    ng = n_gal / C.VBOX
    v_ret = C.VBOX * (1.0 - 1.0 / C.NJN)
    ng_jk = (n_gal - counts) / v_ret                      # region order 0..99 == w_p realization order
    var_jk = (C.NJN - 1) / C.NJN * np.sum((ng_jk - ng_jk.mean()) ** 2)
    var_poisson = ng / C.VBOX
    K.log(f"N_g = {n_gal} ({n_c} centrals + {n_s} satellites), V = {C.VBOX:.3e}, n_g = {ng:.6e} h^3 Mpc^-3")
    K.log(f"JK mean {ng_jk.mean():.6e} (== n_g to roundoff: {abs(ng_jk.mean() - ng) / ng:.2e})")
    K.log(f"sigma(n_g) jackknife {np.sqrt(var_jk):.4e} ({100 * np.sqrt(var_jk) / ng:.2f}%)  |  Poisson {np.sqrt(var_poisson):.4e} "
          f"({100 * np.sqrt(var_poisson) / ng:.3f}%)  |  ratio JK/Poisson {np.sqrt(var_jk / var_poisson):.1f}")
    K.log("   (jackknife includes large-scale sample variance; Poisson is shot noise only. The Fisher stage uses the jackknife.)")
    if not np.isclose(ng_jk.mean(), ng, rtol=1e-12):
        raise K.ValidationError("jackknife mean of n_g != full-sample n_g: retained-volume bookkeeping is wrong")

    hod_fid = K.hod_fiducials()
    data = dict(ng_fiducial=ng, ng_jk=ng_jk, regions=np.arange(C.NJN), counts_removed=counts, var_jk=var_jk,
                var_poisson=var_poisson, n_gal=n_gal, v_retained=v_ret)

    K.log("-- dn_g/dtheta (HOD) --")
    for tag, frac in ({"5": C.HOD_STEPS["5"]} if a.smoke else C.HOD_STEPS).items():
        for p in (["alpha"] if a.smoke else C.HOD_PARAMS):
            dtheta, kind = K.hod_dtheta(p, frac, hod_fid)
            _, _, cp, sp = K.hod_job(p, "plus", tag)
            _, _, cm, sm = K.hod_job(p, "minus", tag)
            n_p, n_m = K.count_rows(cp, sp), K.count_rows(cm, sm)
            data[f"dng__{p}__{tag}"] = (n_p - n_m) / (C.VBOX * dtheta)
            K.log(f"  {p:8s} ±{100 * frac:g}%  N+={n_p} N-={n_m}  dtheta={dtheta:.6g} ({kind})  dn_g={data[f'dng__{p}__{tag}']:.5e}")
    K.log("-- dn_g/dtheta (cosmology) --")
    for p in (["Om"] if a.smoke else C.COSMO_PARAMS):
        _, _, cp, sp = K.cosmo_job(p, "plus")
        _, _, cm, sm = K.cosmo_job(p, "minus")
        n_p, n_m = K.count_rows(cp, sp), K.count_rows(cm, sm)
        data[f"dng__{p}__cosmo"] = (n_p - n_m) / (C.VBOX * 2 * C.COSMO_DELTA[p])
        K.log(f"  {p:3s}  N+={n_p} N-={n_m}  dtheta={2 * C.COSMO_DELTA[p]:.6g}  dn_g={data[f'dng__{p}__cosmo']:.5e}")

    np.savez(f_out, **data)
    K.write_json(f_rep, {"ng": ng, "sigma_jk": np.sqrt(var_jk), "sigma_poisson": np.sqrt(var_poisson),
                         "ratio": np.sqrt(var_jk / var_poisson), "provenance": K.provenance()})
    K.log(f"saved {f_out.name}, {f_rep.name}\nNext: python 04_fisher_wpng.py")
    return 0


if __name__ == "__main__":
    K.guarded_main(main)
