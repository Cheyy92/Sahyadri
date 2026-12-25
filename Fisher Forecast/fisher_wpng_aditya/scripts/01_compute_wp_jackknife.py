"""
01_compute_wp_jackknife.py — full-sample w_p, 100 delete-one jackknife realizations (raw AND hole-corrected),
and the w_p jackknife covariance, on the shared catalogue and the verified 100-region mask.

    python 01_compute_wp_jackknife.py [--smoke] [--overwrite] [--nthreads N]

* wp comes from WpProvider: in the default `cache_merge` mode the validated wp_shared.py cache is re-binned exactly
  (no pair counting at all); in `corrfunc` mode missing evaluations are computed with Corrfunc (submit as a batch job).
* The delete-one + Corrfunc-periodic estimator is biased by the removed column; `hole_factors` (ported from wp_shared.py,
  computed on the exact fine edges) corrects each realization. Raw and corrected realizations are both saved.
* Writes (existing files are never overwritten without --overwrite):
    {OUT}/01_wp_jackknife_realizations.npz   raw + corrected realizations, shape (N_JK, N_RP)   [saved before any check]
    {OUT}/01_wp_jackknife.npz                full wp, means, covariances, correlations, errors (raw + corrected)
    {OUT}/01_report.json                     diagnostics + provenance
"""
import argparse

import numpy as np

import config as C
import wpng_core as K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="3 jackknife regions only; no covariance")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--nthreads", type=int, default=C.NTHREADS)
    a = ap.parse_args()

    out = K.out_dir(a.smoke)
    f_real, f_main, f_rep = out / "01_wp_jackknife_realizations.npz", out / "01_wp_jackknife.npz", out / "01_report.json"
    K.refuse_overwrite([f_real, f_main, f_rep], a.overwrite)

    K.log(f"binning: source={C.WP_SOURCE}, {C.N_RP_BINS} bins, rp {C.RP_MIN:.3f}-{C.RP_MAX:.3f} Mpc/h, pimax {C.PI_MAX}")
    pos, n_c, n_s = K.load_fiducial()
    reg, counts = K.load_mask(pos)
    K.log(f"catalogue {len(pos)} galaxies ({n_c}+{n_s}); mask validated: {C.NJN} regions, N per region {counts.min()}-{counts.max()}")

    prov = K.WpProvider(a.nthreads)
    c_fine = K.hole_factors(C.FINE_EDGES)
    K.log(f"hole correction c(rp) on the fine edges: min {c_fine.min():.5f} max {c_fine.max():.5f}")

    rp, wp_full = prov.coarse("fiducial", pos, {"kind": "fiducial"})
    msha = K.mask_sha(reg)
    ks = np.arange(3 if a.smoke else C.NJN)
    raw, cor = [], []
    for k in ks:
        pos_k = pos[reg != k]
        rp_f, wp_f = prov.fine(f"jk_{k:03d}", pos_k, K.jk_extra(k, msha))
        raw.append(K.fine_to_coarse(rp_f, wp_f, len(pos_k))[1])
        cor.append(K.fine_to_coarse(rp_f, wp_f, len(pos_k), c_fine)[1])
        if (k + 1) % 25 == 0:
            K.log(f"  region {k + 1}/{len(ks)}")
    raw, cor = np.array(raw), np.array(cor)               # (N_JK, N_RP): rows are realizations
    np.savez(f_real, wp_raw=raw, wp_corrected=cor, regions=ks, counts_removed=counts[ks], rp=rp, wp_full=wp_full)
    K.log(f"saved {f_real.name}  (realizations shape {raw.shape})")

    if a.smoke:
        K.log("[smoke] statistics skipped (need >= N_RP + 3 realizations). Mask, cache verification and re-binning work.")
        K.write_json(f_rep, {"smoke": True, "provenance": K.provenance(provider=prov)})
        return 0

    res = {}
    for lab, W in (("raw", raw), ("corrected", cor)):
        mean, cov, corr, err, rep = K.jk_stats(W, lab)
        rep["max_rel_diff_JKmean_vs_full"] = float(np.max(np.abs(mean - wp_full) / np.abs(wp_full)))
        rep["frac_err_min"], rep["frac_err_max"] = float((err / np.abs(wp_full)).min()), float((err / np.abs(wp_full)).max())
        rep["pca"] = K.pca_report(W, counts[ks])
        res[lab] = (mean, cov, corr, err, rep)
        K.log(f"  [{lab:9s}] cond(R) {rep['cond_corr']:.3e}  max|JKmean/full-1| {100 * rep['max_rel_diff_JKmean_vs_full']:.2f}%  "
              f"corr min {rep['corr_min']:.3f}  PC1 share {rep['pca']['pc1_share']:.2f}  "
              f"corr(PC1,N_removed) {rep['pca']['corr_pc1_vs_region_ngal']:.2f}")
    d = res["corrected"][4]["max_rel_diff_JKmean_vs_full"]
    if d > C.MEAN_FAIL:
        raise K.ValidationError(f"hole-corrected jackknife mean differs from the full-sample wp by {100 * d:.2f}% "
                                f"(> {100 * C.MEAN_FAIL:.0f}%): the delete-one estimator is not understood")
    if d > C.MEAN_WARN:
        K.log(f"  WARNING: corrected mean differs from full wp by {100 * d:.2f}% (> {100 * C.MEAN_WARN:.1f}%)")

    prim = res[C.WP_ESTIMATOR]
    data = dict(rp=rp, rp_edges=C.RP_EDGES, wp_full=wp_full, regions=ks, counts_removed=counts[ks],
                hole_factor_fine=c_fine, fine_edges=C.FINE_EDGES, n_gal=len(pos), primary=C.WP_ESTIMATOR,
                wp_raw=raw, wp_corrected=cor, cov_wp=prim[1], corr_wp=prim[2], err_wp=prim[3])
    for lab in ("raw", "corrected"):
        m, cv, co, er, _ = res[lab]
        data.update({f"wp_mean_{lab}": m, f"cov_{lab}": cv, f"corr_{lab}": co, f"err_{lab}": er})
    np.savez(f_main, **data)
    ratio = res["corrected"][3] / res["raw"][3]
    K.log(f"error ratio corrected/raw: {ratio.min():.4f}-{ratio.max():.4f}")
    K.write_json(f_rep, {"raw": res["raw"][4], "corrected": res["corrected"][4], "primary": C.WP_ESTIMATOR,
                         "provenance": K.provenance(provider=prov)})
    K.log(f"saved {f_main.name}, {f_rep.name}   (primary estimator for the Fisher stage: {C.WP_ESTIMATOR})")
    K.log("Next: python 02_compute_wp_derivatives.py")
    return 0


if __name__ == "__main__":
    K.guarded_main(main)
