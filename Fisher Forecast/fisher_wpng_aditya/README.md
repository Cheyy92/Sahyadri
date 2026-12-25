# WP + Number-Density Fisher Forecast

## Overview

This directory contains Aditya Gowari's independent implementation of a Fisher forecast pipeline combining the projected two-point correlation function, \(w_p(r_p)\), with galaxy number density, \(n_g\).

The pipeline constructs a 16-element data vector consisting of 15 projected correlation-function bins and one number-density observable. It evaluates parameter derivatives, constructs the covariance and Fisher matrix, and generates diagnostic plots.

This is a separate WP + number-density analysis. It complements the existing VVF + number-density Fisher analysis in the parent repository; it does not replace or modify that workflow.

## Directory Structure

```text
fisher_wpng_aditya/
├── README.md
├── scripts/
│   ├── 00_inspect_inputs.py
│   ├── 01_compute_wp_jackknife.py
│   ├── 02_compute_wp_derivatives.py
│   ├── 03_compute_ng_stats.py
│   ├── 04_fisher_wpng.py
│   ├── 05_corner_plot.py
│   ├── _fits_reader.py
│   ├── config.py
│   ├── wpng_core.py
│   └── run_pipeline.sh
├── results/
│   ├── numerical outputs (.npz)
│   ├── reports and diagnostics (.json, .txt)
│   └── plots (.pdf, .png)
└── results_shared/
    └── validated/
        └── validation_report.json
```

## Pipeline Stages

The pipeline is organised into five stages:

| Stage | Script | Purpose |
|---|---|---|
| 00 | `00_inspect_inputs.py` | Inspect and validate input data |
| 01 | `01_compute_wp_jackknife.py` | Compute WP jackknife statistics |
| 02 | `02_compute_wp_derivatives.py` | Compute parameter derivatives |
| 03 | `03_compute_ng_stats.py` | Compute number-density statistics |
| 04 | `04_fisher_wpng.py` | Construct and evaluate the Fisher matrix |
| 05 | `05_corner_plot.py` | Generate constraints and diagnostic plots |

## Execution

Run commands from the `scripts/` directory.

```bash
cd scripts
```

Check the Python syntax and shell script:

```bash
bash run_pipeline.sh check
```

Inspect inputs:

```bash
bash run_pipeline.sh inspect
```

Run the smoke test:

```bash
bash run_pipeline.sh smoke
```

Run the computation stages:

```bash
bash run_pipeline.sh compute
```

Run the Fisher analysis:

```bash
bash run_pipeline.sh fisher
```

Generate plots:

```bash
bash run_pipeline.sh plot
```

The pipeline also supports additional options, including `--overwrite` for the compute stage.

## Outputs

The `results/` directory contains:

- WP jackknife statistics and realizations.
- Parameter derivative arrays and diagnostics.
- Number-density statistics.
- Fisher matrix and summary reports.
- Parameter constraint and correlation plots.
- Data-vector and Fisher-spectrum diagnostics.

The validation report is stored separately under `results_shared/validated/`.

## Analysis Configuration and Inputs

The pipeline depends on simulation catalogues, masks, and shared analysis resources from the parent Sahyadri repository and the Pegasus analysis environment.

These input datasets and shared caches are not bundled with this contribution. The paths and environment settings must be configured for the execution environment before running the computational stages.

## Current Status and Limitations

This is a preliminary Fisher forecast analysis, not a final parameter-constraint result.

The current diagnostics identify issues requiring further investigation:

- The \(\kappa\) and \(\sigma\) derivatives show instability.
- Cosmological derivative step sizes require further verification.
- The covariance is estimated from a single simulation box.
- The jackknife regions may not capture modes larger than the region scale.
- The Fisher forecast uses a Gaussian likelihood approximation.

The numerical outputs and plots are retained to document the current analysis state and support subsequent validation.

## Author

**Aditya Gowari**

WP + Number-Density Fisher Forecast Analysis
