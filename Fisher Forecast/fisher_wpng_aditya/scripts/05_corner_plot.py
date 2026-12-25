"""
05_corner_plot.py — corner plot and diagnostics drawn ONLY from {OUT}/04_fisher_wpng.npz.

    python 05_corner_plot.py [--overwrite]

Nothing is recomputed: the parameter covariance, coordinates, labels, fiducial values and flags are read from the Fisher stage,
so the displayed errors, labels and correlations are exactly those of 04. Consistency checks (raise ValidationError):
  * the stored coordinate names equal config's current convention (As vs lnAs),
  * sigma_marg == sqrt(diag(cov_theta)),  corr_theta == cov_theta / (sigma sigma^T),  cov_theta @ F == I.

Contours are 2-D Gaussian confidence regions with the CORRECT joint levels (Delta chi^2 = 2.30 / 6.18 for 68.3% / 95.4%, 2 dof),
centred on the fiducial values, using the marginal 2x2 sub-covariance. The 1-D panels are marginal Gaussians.
If F is rank deficient (status != OK) NO contours are drawn: only the eigenvalue spectrum is produced.
Weak parameters (sigma > config.WEAK_SIGMA_OVER_SCALE x scale) and parameters whose derivatives were flagged are marked in the
axis labels; the Fisher forecast is a local, Gaussian approximation and is not a posterior.

Writes (PNG + PDF): 05_corner_wpng, 05_correlation_theta, 05_fisher_spectrum, 05_constraints, 05_data_vector
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from scipy.stats import chi2

import config as C
import wpng_core as K

BASES = ["05_corner_wpng", "05_correlation_theta", "05_fisher_spectrum", "05_constraints", "05_data_vector"]
LEVELS = [(0.6827, "tab:blue", "68.3%"), (0.9545, "lightsteelblue", "95.4%")]


def load(out):
    p = out / "04_fisher_wpng.npz"
    K.need_file(p, "stage 04 output (run 04_fisher_wpng.py)")
    z = np.load(p, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["names"] = [str(x) for x in d["param_names"]]
    d["labels"] = [str(x) for x in d["param_labels_latex"]]
    for k in ("status", "estimator", "cross_cov", "hartlap_mode", "hod_step"):
        d[k] = str(d[k])
    return d


def validate(d):
    if d["names"] != K.coord_names():
        raise K.ValidationError(f"stage 04 coordinates {d['names']} != current config convention {K.coord_names()} "
                                f"(was 04 run with a different WPNG_AS_COORD?)")
    if d["status"] != "OK":
        return
    cov, sig = d["cov_theta"], d["sigma_marg"]
    if np.abs(cov - cov.T).max() > 1e-12 * np.abs(cov).max():
        raise K.ValidationError("cov_theta is not symmetric")
    if not np.allclose(np.sqrt(np.diag(cov)), sig, rtol=1e-10, atol=0):
        raise K.ValidationError("sigma_marg != sqrt(diag(cov_theta))")
    if not np.allclose(d["corr_theta"], cov / np.outer(sig, sig), rtol=1e-10, atol=1e-12):
        raise K.ValidationError("corr_theta inconsistent with cov_theta")
    r = np.abs(cov @ d["F"] - np.eye(len(sig))).max()
    if r > 1e-6:
        K.log(f"WARNING: max |cov_theta F - I| = {r:.2e} (ill-conditioned Fisher matrix; interpret with care)")


def tags(d):
    """Axis-label tags: weak parameters and parameters with flagged derivatives."""
    t = []
    for w, f in zip(d["weak"], d["deriv_flags"]):
        s = ""
        if bool(w):
            s += " (weak)"
        if str(f).upper() in ("UNSTABLE", "CHECK"):
            s += f" [{str(f).upper()}]"
        t.append(s)
    return t


def footer(d):
    return (f"w_p+n_g Fisher (local Gaussian approx.)  estimator={d['estimator']}  cross-cov={d['cross_cov']}  "
            f"Hartlap={d['hartlap_mode']} (h={float(d['hartlap_factor']):.3f})  HOD step ±{100 * C.HOD_STEPS[d['hod_step']]:g}%  "
            f"N_JK={int(d['n_realizations'])}  cosmology steps [CONFIRM]  NOT FINAL")


def save(fig, out, base):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{base}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return base


def ellipse(ax, cov2, mean, level, **kw):
    w, v = np.linalg.eigh(cov2)
    k = np.sqrt(chi2.ppf(level, df=2))
    ang = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
    ax.add_patch(Ellipse(mean, 2 * k * np.sqrt(w[1]), 2 * k * np.sqrt(w[0]), angle=ang, **kw))


def corner(d, out):
    n = len(d["names"])
    fid, cov, sig = d["fiducial"], d["cov_theta"], d["sigma_marg"]
    tg = tags(d)
    fig, axs = plt.subplots(n, n, figsize=(1.9 * n, 1.9 * n))
    lim = [(fid[i] - 3 * sig[i], fid[i] + 3 * sig[i]) for i in range(n)]
    for i in range(n):
        for j in range(n):
            ax = axs[i, j]
            if j > i:
                ax.axis("off")
                continue
            if i == j:
                x = np.linspace(*lim[i], 200)
                ax.plot(x, np.exp(-0.5 * ((x - fid[i]) / sig[i]) ** 2), "k-", lw=1)
                ax.axvline(fid[i], color="r", lw=0.6)
                ax.set_xlim(lim[i])
                ax.set_yticks([])
                ax.set_title(f"σ={sig[i]:.2e}", fontsize=7)
            else:
                sub = cov[np.ix_([j, i], [j, i])]
                for lev, col, _ in reversed(LEVELS):
                    ellipse(ax, sub, (fid[j], fid[i]), lev, fc=col, ec="k", lw=0.5, alpha=0.7)
                ax.plot(fid[j], fid[i], "r+")
                ax.set_xlim(lim[j])
                ax.set_ylim(lim[i])
            if i == n - 1:
                ax.set_xlabel(d["labels"][j] + tg[j], fontsize=7)
                ax.tick_params(axis="x", labelsize=5, rotation=60)
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(d["labels"][i] + tg[i], fontsize=7)
                ax.tick_params(axis="y", labelsize=5)
            elif i != j:
                ax.set_yticklabels([])
    fig.legend(handles=[plt.Line2D([], [], color=c, lw=6, label=l) for _, c, l in LEVELS], loc="upper right")
    fig.suptitle("Fisher confidence regions (2-D joint levels), centred on the fiducial values\n" + footer(d), fontsize=7)
    return save(fig, out, "05_corner_wpng")


def correlation(d, out):
    R, n = d["corr_theta"], len(d["names"])
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(R, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(d["labels"], rotation=45)
    ax.set_yticklabels(d["labels"])
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax)
    ax.set_title("Parameter correlation matrix (from cov_theta, marginalised)\n" + footer(d), fontsize=7)
    return save(fig, out, "05_correlation_theta")


def spectrum(d, out):
    w, V, wn, n = d["eval_F_scaled"], d["evec_F_scaled"], d["eval_F_norm"], len(d["names"])
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={"width_ratios": [1, 1, 1.2]})
    tiny = np.finfo(float).tiny
    a1.semilogy(range(1, n + 1), np.clip(w, tiny, None), "o-")
    a1.axhline(1.0 / C.WEAK_SIGMA_OVER_SCALE ** 2, color="orange", ls=":", label="sigma_mode = weak threshold")
    a1.set_xlabel("mode (descending)")
    a1.set_ylabel(r"eigenvalue of $F_s$ (parameter-scale coordinates)")
    a1.legend(fontsize=7)
    a1.set_title("physical view: weak directions", fontsize=8)
    a2.semilogy(range(1, n + 1), np.clip(wn, tiny, None), "s-", color="tab:green")
    a2.axhline(float(d["rank_tol_norm"]), color="r", ls="--", label="rank tolerance (10 p eps lambda_max)")
    a2.set_xlabel("mode (descending)")
    a2.set_ylabel("eigenvalue of unit-diagonal F")
    a2.legend(fontsize=7)
    a2.set_title(f"rank test: status {d['status']}, rank {int(d['rank'])}/{n}, cond {float(d['cond']):.2e}", fontsize=8)
    im = a3.imshow(np.abs(V), vmin=0, vmax=1, cmap="viridis", aspect="auto")
    a3.set_yticks(range(n))
    a3.set_yticklabels(d["labels"])
    a3.set_xticks(range(n))
    a3.set_xticklabels(range(1, n + 1))
    a3.set_xlabel("mode (descending eigenvalue of $F_s$)")
    a3.set_title("|eigenvector components| of $F_s$", fontsize=8)
    fig.colorbar(im, ax=a3)
    fig.suptitle(footer(d), fontsize=7)
    return save(fig, out, "05_fisher_spectrum")


def constraints(d, out):
    n, sc = len(d["names"]), d["scale"]
    x = np.arange(n)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x - 0.2, d["sigma_marg"] / sc, 0.4, label="marginalised σ / scale")
    ax.bar(x + 0.2, d["sigma_cond"] / sc, 0.4, label="conditional σ / scale (others fixed)")
    ax.axhline(C.WEAK_SIGMA_OVER_SCALE, color="r", ls="--", label="weak threshold (heuristic)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([l + t.replace(" ", "\n") for l, t in zip(d["labels"], tags(d))], fontsize=7)
    ax.set_ylabel("σ / scale   (scale = |fiducial|, or 1 dex for log10 M)")
    ax.legend(fontsize=7)
    ax.set_title(footer(d), fontsize=7)
    return save(fig, out, "05_constraints")


def datavector(d, out):
    R, rp = d["joint_corr"], d["rp"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    im = a1.imshow(R, vmin=min(0, R.min()), vmax=1, cmap="viridis")
    a1.set_xticks(range(len(R)))
    a1.set_xticklabels(d["data_labels"], rotation=90, fontsize=5)
    a1.set_yticks(range(len(R)))
    a1.set_yticklabels(d["data_labels"], fontsize=5)
    fig.colorbar(im, ax=a1)
    a1.set_title("joint correlation matrix of [w_p, n_g] (used covariance)", fontsize=8)
    a2.semilogx(rp, R[:-1, -1], "o-")
    a2.axhline(0, color="k", lw=0.5)
    a2.set_xlabel(r"$r_p$ [Mpc/$h$, assumed]")
    a2.set_ylabel(r"$r(w_{p,i}, n_g)$")
    a2.set_title("cross-correlation w_p – n_g (jackknife)", fontsize=8)
    fig.suptitle(footer(d), fontsize=7)
    return save(fig, out, "05_data_vector")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    out = K.out_dir(False)
    K.refuse_overwrite([out / f"{b}.{e}" for b in BASES for e in ("png", "pdf")], a.overwrite)
    d = load(out)
    validate(d)
    made = [spectrum(d, out), datavector(d, out)]
    if d["status"] == "OK":
        made += [corner(d, out), correlation(d, out), constraints(d, out)]
    else:
        K.log(f"Fisher status is {d['status']}: corner plot, correlation matrix and constraint plot are NOT produced "
              f"(parameter covariance undefined). See 05_fisher_spectrum for the null directions.")
    K.log("wrote: " + ", ".join(made) + f"  (PNG+PDF) in {out}")
    return 0


if __name__ == "__main__":
    K.guarded_main(main)
