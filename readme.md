# Galaxy Halo Occupation & Cosmological Parameter Forecasting Using VVF

## Project Overview

This computational cosmology project investigates the constraining power of the Voronoi Volume Function (VVF) on cosmological and Halo Occupation Distribution (HOD) parameters using mock galaxy catalogues generated from the Sahyadri N-body simulation suite.

The pipeline involves galaxy population modelling, observable measurements, numerical derivative estimation, Jackknife covariance estimation, Fisher matrix forecasting, and posterior visualization.

The primary objective is to quantify the complementary information provided by VVF percentiles alongside conventional galaxy clustering statistics and investigate their potential to break parameter degeneracies.

## Observables

The observables considered in this project are:

- $w_p$: Projected two-point correlation function.
- $n_g$: Galaxy number density.
- VVF: Voronoi Volume Function, characterized by the following five percentiles:

$$
\mathrm{VVF} = \{y_{2.5}, y_{16}, y_{50}, y_{84}, y_{97.5}\}.
$$

The currently implemented joint data vector is

$$
\mathbf{O} =
\begin{pmatrix}
y_{2.5} & y_{16} & y_{50} & y_{84} & y_{97.5} & n_g
\end{pmatrix}^{T}.
$$

## Parameter Space

The current Fisher forecast considers nine parameters, comprising five HOD parameters and four cosmological parameters.

### HOD Parameters

| Parameter | Description |
|---|---|
| $\alpha$ | Power-law slope of satellite occupation |
| $\kappa$ | Satellite occupation mass threshold scaling |
| $\sigma_{\log M}$ | Scatter in central galaxy occupation |
| $\log M_1$ | Characteristic satellite occupation mass parameter |
| $\log M_{\rm cut}$ | Characteristic central galaxy occupation mass threshold |

### Cosmological Parameters

| Parameter | Description | Fiducial Value |
|---|---|---:|
| $\Omega_m$ | Matter density parameter | 0.3138 |
| $n_s$ | Scalar spectral index | 0.9649 |
| $h$ | Dimensionless Hubble parameter | 0.6736 |
| $A_s$ | Amplitude of primordial scalar perturbations | $2.0989 \times 10^{-9}$ |

Additional cosmological variations in $w$ and $\Omega_k$ are available within the Sahyadri simulation suite but are not currently included in the Fisher forecast.

## Pipeline Architecture

### 1. Mock Galaxy Catalogue Generation

Dark matter halo catalogues from the Sahyadri simulation suite are populated with galaxies using an HOD prescription.

Galaxy populations are generated for fiducial and perturbed parameter configurations to evaluate the response of galaxy clustering statistics to variations in HOD and cosmological parameters.

Measurements are performed in both real space and redshift space.

### 2. Numerical Derivative Estimation

Numerical derivatives of VVF percentiles and galaxy number density are evaluated with respect to HOD and cosmological parameters using central finite differences:

$$
\frac{\partial O_i}{\partial \theta_j}
\simeq
\frac{
O_i(\theta_j+\Delta\theta_j)
- O_i(\theta_j-\Delta\theta_j)
}{
2\Delta\theta_j
}.
$$

HOD derivatives are evaluated using parameter variations of $\pm 2.5\%$ and $\pm 5\%$, while cosmological derivatives are obtained using the corresponding perturbed Sahyadri simulation boxes.

The current joint forecast uses a derivative matrix of dimensions $6\times9$:

$$
D_{ij}=\frac{\partial O_i}{\partial\theta_j}.
$$

The joint derivative matrix is constructed as

$$
D_{\rm joint} =
\begin{pmatrix}
D_{\rm VVF}\\
D_{n_g}
\end{pmatrix},
$$

where $D_{\rm VVF}$ has dimensions $5\times9$ and $D_{n_g}$ has dimensions $1\times9$.

For additional details regarding derivative estimation, refer to the Derivatives of VVF documentation.

### 3. Jackknife Covariance Estimation

The simulation volume is partitioned into 144 spatial Jackknife regions using a $12\times12$ subdivision in the transverse plane.

Leave-one-out realizations are generated for VVF percentiles and galaxy number density using consistent spatial subdivisions.

The covariance matrix is estimated as

$$
C_{ij} =
\frac{N_{\rm JK}-1}{N_{\rm JK}}
\sum_{k=1}^{N_{\rm JK}}
\left(O_i^{(k)}-\overline{O}_i\right)
\left(O_j^{(k)}-\overline{O}_j\right).
$$

The joint covariance matrix incorporates cross-covariances between VVF percentiles and galaxy number density:

$$
C_{\rm joint} =
\begin{pmatrix}
C_{\rm VVF} & C_{{\rm VVF},n_g}\\
C_{n_g,{\rm VVF}} & C_{n_g}
\end{pmatrix}.
$$

Correlation matrices are subsequently constructed using

$$
R_{ij}=\frac{C_{ij}}{\sqrt{C_{ii}C_{jj}}}.
$$

Covariance and correlation matrices are examined for numerical stability, positive definiteness, and conditioning.

### 4. Fisher Matrix Forecasting

Under the Gaussian likelihood approximation with parameter-independent observable covariance, the Fisher information matrix is calculated as

$$
F=D^TC^{-1}D.
$$

To account for the significantly different numerical scales of the parameters, the Fisher analysis is performed using scaled parameter deviations:

$$
q_i=\frac{\theta_i-\theta_{i,\rm fid}}{s_i}.
$$

Fractional deviations are used for non-logarithmic parameters, while absolute deviations in dex are used for logarithmic mass parameters.

The corresponding scaled derivative matrix is

$$
D_{\rm scaled}=DS,
$$

where $S=\mathrm{diag}(s_1,\ldots,s_9)$.

The scaled Fisher matrix is therefore

$$
F_{\rm scaled} =
D_{\rm scaled}^{T}C^{-1}D_{\rm scaled}.
$$

### 5. Posterior Construction

Three complementary parameter forecasts are currently investigated:

- **HOD-only forecast:** Varying the five HOD parameters while fixing cosmological parameters.
- **Cosmology-only forecast:** Varying the four cosmological parameters while fixing HOD parameters.
- **Joint forecast:** Investigating the constrained parameter combinations within the full nine-dimensional parameter space.

For invertible Fisher matrices, the parameter covariance is obtained using

$$
\Sigma=F^{-1}.
$$

The resulting Gaussian parameter distributions are visualized using posterior corner plots.

### 6. Fisher Matrix Rank and Parameter Degeneracies

Since the current joint data vector contains six observables and the parameter space contains nine parameters, the joint Fisher matrix satisfies

$$
\mathrm{rank}(F_{\rm joint})\leq6.
$$

The preliminary analysis yields:

| Forecast | Matrix Dimensions | Rank |
|---|---:|---:|
| VVF only | $9\times9$ | 5 |
| VVF + $n_g$ | $9\times9$ | 6 |
| HOD-only conditional forecast | $5\times5$ | 5 |
| Cosmology-only conditional forecast | $4\times4$ | 4 |

The inclusion of galaxy number density introduces an additional independently constrained parameter combination.

The full joint Fisher matrix nevertheless contains three unconstrained directions. Consequently, a conventional nine-dimensional marginalized Gaussian posterior cannot be constructed without additional observables or informative priors.

The preliminary joint corner plot is generated by projecting onto the constrained Fisher eigenspace. It represents a constrained-subspace visualization rather than a fully marginalized posterior.

No informative parameter priors are imposed in the current analysis.

## Current Results

The following visualizations have been generated for the preliminary redshift-space Fisher analysis:

| Output File | Description |
|---|---|
| `VVF_correlation_matrix.pdf` | Correlation matrix of the five VVF percentiles |
| `VVF_ng_correlation_matrix.pdf` | Joint VVF and galaxy number density correlation matrix |
| `VVF_ng_HOD_corner.pdf` | Conditional HOD parameter posterior |
| `VVF_ng_cosmo_corner.pdf` | Conditional cosmological parameter posterior |
| `VVF_ng_joint_constrained_corner.pdf` | Joint constrained-eigenspace visualization |

## Directory Structure

```text
.
├── BGS/                         # Bright Galaxy Sample selection cuts
├── Derivatives/                 # Numerical derivative estimation
│   ├── derivatives/             # Derivative tables and validation plots
│   ├── minus_2_5/               # -2.5% HOD perturbations
│   ├── minus_5/                 # -5% HOD perturbations
│   ├── plus_2_5/                # +2.5% HOD perturbations
│   ├── plus_5/                  # +5% HOD perturbations
│   ├── var_As_m2048/            # Negative As perturbation
│   ├── var_As_p2048/            # Positive As perturbation
│   ├── var_h_m2048/             # Negative h perturbation
│   ├── var_h_p2048/             # Positive h perturbation
│   ├── var_ns_m2048/            # Negative ns perturbation
│   ├── var_ns_p2048/            # Positive ns perturbation
│   ├── var_Ok_m2048/            # Negative curvature perturbation
│   ├── var_Ok_p2048/            # Positive curvature perturbation
│   ├── var_Om_m2048/            # Negative matter density perturbation
│   ├── var_Om_p2048/            # Positive matter density perturbation
│   ├── var_w_m2048/             # Negative dark energy perturbation
│   └── var_w_p2048/             # Positive dark energy perturbation
├── Fisher Forecast/             # Fisher analysis and posterior construction
├── JackKnife/                   # Jackknife covariance estimation
│   ├── Figures/                 # Covariance and diagnostic figures
│   ├── Notebook/                # Analysis notebooks
│   ├── Papers_to_refer/         # Reference literature
│   ├── real_results/            # Real-space covariance outputs
│   ├── rsd_results/             # Redshift-space covariance outputs
│   └── scripts/                 # Automated Jackknife scripts
├── modified_poisson/            # Stochastic galaxy occupation modelling
├── Ran_Fac/                     # Random catalogue convergence analysis
├── SDSS_Sahyadri/               # SDSS galaxy sample mapping tutorials
└── spectrophotogroup/           # Group galaxy processing tools
```

The `sahyadri-sandbox` directory is maintained separately as a local dependency and is excluded from this repository.

## Sahyadri Cosmological Variations

The Sahyadri simulation suite provides paired cosmological parameter variations around a fiducial simulation.

| Simulation Variation | Parameter | Included in Current Forecast |
|---|---|---|
| `var_Om_p/m2048` | Matter density, $\Omega_m$ | Yes |
| `var_As_p/m2048` | Primordial scalar amplitude, $A_s$ | Yes |
| `var_h_p/m2048` | Hubble parameter, $h$ | Yes |
| `var_ns_p/m2048` | Scalar spectral index, $n_s$ | Yes |
| `var_w_p/m2048` | Dark energy equation of state, $w$ | No |
| `var_Ok_p/m2048` | Spatial curvature, $\Omega_k$ | No |
| `default2048` | Fiducial cosmology | Baseline |

## Project Status and Roadmap

### Completed

- [x] Mock galaxy population generation for perturbed HOD parameters.
- [x] VVF derivative estimation with respect to HOD parameters.
- [x] VVF derivative estimation with respect to cosmological parameters.
- [x] Galaxy number density derivative estimation.
- [x] Jackknife covariance estimation for VVF percentiles.
- [x] Joint covariance estimation for VVF and galaxy number density.
- [x] Covariance conditioning and numerical stability analysis.
- [x] Joint VVF and number density Fisher matrix construction.
- [x] Fisher matrix eigenvalue and rank analysis.
- [x] Conditional HOD and cosmological posterior construction.
- [x] Joint constrained-eigenspace visualization.
- [x] Correlation matrix and posterior corner plot generation.

### Ongoing and Planned

- [ ] Projected two-point correlation function derivative and covariance analysis.
- [ ] Joint covariance estimation incorporating $w_p$, $n_g$, and VVF.
- [ ] Fisher forecasts for $w_p+n_g$.
- [ ] Combined Fisher forecasts for $w_p+n_g+\mathrm{VVF}$.
- [ ] Comparison of posterior contour orientations and sizes across observable combinations.
- [ ] Quantification of the complementary constraining power of VVF.
- [ ] Investigation of parameter degeneracies and the impact of informative priors.
- [ ] Improved covariance and derivative estimates using additional simulation realizations.

## Dependencies

The analysis primarily utilizes:

- NumPy
- SciPy
- Astropy
- Matplotlib
- Corner
- Sahyadri simulation and HOD utilities

Large simulation files, temporary outputs, HPC job logs, and external simulation dependencies are maintained separately from the analysis repository.

## Acknowledgements

This project utilizes the Sahyadri N-body simulation suite and associated mock galaxy catalogue generation utilities.

The analysis is being carried out in collaboration with researchers at the Inter-University Centre for Astronomy and Astrophysics (IUCAA) and the Tata Institute of Fundamental Research (TIFR).
