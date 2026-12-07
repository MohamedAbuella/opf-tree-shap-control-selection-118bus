# OPF Control-Variable Selection (SHAP) — IEEE 118-Bus System

[![Live Dashboard Preview](https://img.shields.io/badge/📊_Explore_Interactive_Dashboard-Click_Here-blue?style=for-the-badge)](https://MohamedAbuella.github.io/opf-tree-shap-control-selection-118bus/)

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
- **SHAP vs Baselines:** side-by-side rankings and cost/violation performance comparisons at equal subset sizes (k).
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
```

This script executes the simulation pipeline and outputs `results.json` and `dashboard.html`. Rename `dashboard.html` to `index.html` to update the GitHub Pages deployment. Fixed random seeds ensure reproducibility, though minor numerical variations may occur across different library versions.

## Methodology

- **Network:** IEEE 118-bus system (118 buses, 173 lines, 13 transformers, 54 generators) modeled via `pandapower.networks.case118()`.
- **Control Variables (134 total):** Includes active power generation settings (`Pg`), generator voltage setpoints (`Vg`), transformer tap ratios (`T`), and shunt reactive compensation (`Qsh`).
- **Surrogate & SHAP Ranking:** Samples across controls are evaluated via power flow to model voltage violations and generation costs, with SHAP ranking controls by their attribution importance.
- **OPF Solver:** SLSQP (up to 40 iterations) optimizes cost and constraint feasibility using only the selected subset of controls while holding others fixed.
- **Compared Selections:** SHAP top-k (e.g., k = 12, 24, 36, 48), sensitivity-based rankings, random selections, and the full control set across load scenarios.

### Experiments

1. **Top-k Control Selection:** Evaluates subset performance against full-space optimization across varying subset sizes.
2. **Augmented Control Groups:** Assesses performance across control combinations and loading levels.
3. **Comparative Benchmarking:** Evaluates SHAP-selected subsets against baseline rankings under identical solver iteration limits.

## Notes and limitations

- SHAP explains the surrogate model rather than the exact non-linear AC OPF directly; surrogate fit metrics ($R^2$) are reported in the dashboard.
- SLSQP solver iterations are capped (max 40 iterations), meaning larger or tightly constrained sets may stop before full convergence.
- Global SHAP importances reflect sampled operating ranges, whereas sensitivity metrics reflect local behavior around a reference point.

## Relation to Previous Work

This implementation extends sensitivity-based control-variable selection for OPF to larger-scale transmission networks (IEEE 118-bus) using SHAP-based feature attribution and interactive result visualization.

## Citation

If you use or build upon the **SHAP control-selection framework, simulation code, or benchmark results** presented in this repository, please cite:

> M. Abuella, *"SHAP-Based Control-Variable Selection for Optimal Power Flow on the IEEE 118-Bus System,"* GitHub Repository, [https://github.com/MohamedAbuella/opf-shap-control-selection-118bus](https://github.com/MohamedAbuella/opf-shap-control-selection-118bus), 2026.

This work builds upon and extends the foundational concept of optimal control-variable selection for power system optimization. If you reference the **original core methodology** for effective control selection in OPF, please cite the base preprint:

> M. Abuella and C. J. Hatziadoniu, "Selection of Most Effective Control Variables for Solving Optimal Power Flow Using Sensitivity Analysis in Particle Swarm Algorithm," arXiv:1601.04150, 2016.

## License

Released under the MIT License.

---
### XAI & Graph Learning for Optimal Power Flow (Research Suite)
Explore the companion repositories in this research series:
- [1. Classical Sensitivity + PSO (IEEE 30-Bus)](https://github.com/MohamedAbuella/opf-control-variable-selection)
- [2. Tree-SHAP Control Selection (IEEE 30-Bus)](https://github.com/MohamedAbuella/opf-shap-control-selection)
- [3. Tree-SHAP Control Selection (GB System)](https://github.com/MohamedAbuella/opf-shap-control-selection-gb)
- [4. Tree-SHAP Control Selection (IEEE 118-Bus)](https://github.com/MohamedAbuella/opf-tree-shap-control-selection-118bus/blob/main/README.md)
- [5. GNN-SHAP Control Selection (IEEE 118-Bus)](https://github.com/MohamedAbuella/opf-gnn-shap-control-selection-118bus)
- [6. Adaptive GNN-SHAP Control Selection (IEEE 118-Bus)](https://github.com/MohamedAbuella/opf-gnn-shap-adaptive-control-selection-118bus)
- [7. Adaptive GNN-SHAP Control Selection (IEEE 300-Bus)](https://github.com/MohamedAbuella/opf-gnn-shap-adaptive-control-selection-300bus)
- [8. Market-Merit-Preserving Adaptive Control Selection (IEEE 300-Bus)](https://github.com/MohamedAbuella/opf-gnn-shap-market-merit-adaptive-control-300bus/blob/main/README.md)
---

