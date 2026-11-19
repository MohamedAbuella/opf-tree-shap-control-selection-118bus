# OPF Control-Variable Selection (SHAP) — IEEE 118-Bus System

[![Live Dashboard Preview](https://img.shields.io/badge/📊_Explore_Interactive_Dashboard-Click_Here-blue?style=for-the-badge)](https://MohamedAbuella.github.io/opf-shap-control-selection-118bus/)

An Optimal Power Flow (OPF) problem involves numerous control variables (generator active powers and voltages, transformer taps, shunt VAR compensators), making optimization over the complete set computationally heavy. This repository adapts control-variable selection techniques to the **IEEE 118-bus transmission network** using surrogate models paired with **SHAP** feature attribution. A surrogate model learns how control settings drive voltage violations and generation costs across sampled operating conditions, and Shapley values attribute outcomes to individual controls. The top-ranked controls are then fed into an OPF solver (SLSQP) and benchmarked against sensitivity-based, random, and full control selections under multiple loading conditions.

## What is in this repository

| File | Purpose |
|---|---|
| `index.html` | The dashboard (results embedded, opens in any browser) |
| `opf_study.py` | Full study: pandapower network, sampling, surrogate training, SHAP ranking, OPF solves, comparison runs, dashboard generation |
| `dashboard_template.html` | Dashboard template filled dynamically by `opf_study.py` |
| `results.json` | Raw results from the latest benchmark run |

## Dashboard

A load-level switch and an experiment switch sit above the interactive tabs.

- **Overview:** an automated findings summary, voltage profiles before and after optimization, and generation costs by control set.
- **SHAP Importance:** mean |SHAP| share per control (combined, violation or cost target) and feature attribution summary plots.
- **OPF Runs:** constraint violation index per solver iteration, detailed results tables, and pandapower reference costs.
- **SHAP vs Baselines:** side-by-side rankings and cost/violation performance comparisons at equal subset sizes ($k$).
- **Method:** a concise overview of the surrogate and explainable attribution pipeline.

Every chart can be downloaded as a PNG or PDF and every table exported as a text file using the control button at its bottom-right corner.

## Quick start

View the dashboard: open `index.html` locally in any browser (requires internet connection for Chart.js and jsPDF scripts), or explore the [live dashboard](https://MohamedAbuella.github.io/opf-shap-control-selection-118bus/).

Re-run the simulation pipeline locally:

```bash
git clone [https://github.com/MohamedAbuella/opf-shap-control-selection-118bus.git](https://github.com/MohamedAbuella/opf-shap-control-selection-118bus.git)
cd opf-shap-control-selection-118bus
pip install pandapower numpy scipy scikit-learn shap
python opf_study.py
