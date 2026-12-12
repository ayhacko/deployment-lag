# Deployment lag: Dwarkesh Patel's release rule in the AI Futures Model

Runs the AI Futures Model (AIFM), with the R&D deployment gap added by
[Eccentr1city/aifm-gap](https://github.com/Eccentr1city/aifm-gap), on Dwarkesh Patel's proposal: a lab may
use a model for AI R&D only after it has been publicly released for some days. Scenarios vary the waiting
window and how readily labs release powerful models.

## What is here

| Path | What it is |
|---|---|
| `dwarkesh/dwarkesh.py` | Runs every scenario for four parameter sets and writes the results below. |
| `dwarkesh/dwarkesh_single.json` | Settings, milestone dates and delays for each scenario. |
| `dwarkesh/dwarkesh_single_timeseries.csv` | Capability, effective compute, ECI, uplift and the R&D model's lag over time (2025–2045). |
| `dwarkesh/dwarkesh_single_milestones.csv` | Milestone dates and capability levels for each scenario. |
| `dwarkesh/asi_delay_summary.csv` | Delay to ASI for every scenario and parameter set. |
| `dwarkesh/scenario_plots.ipynb` | All figures: one per scenario, a summary dot plot, four comparisons and a LaTeX appendix. |
| `dwarkesh/figures/` | The figures as PNG and PDF. |
| `dwarkesh/appendix/` | Appendix PDFs and `appendix.tex`, ready for `\input{appendix/appendix}`. |
| `dwarkesh/aifm-gap-capability-linked-prep.patch` | Changes to the model needed by the "reluctant as models get capable" scenarios. |

## Setup

`aifm-gap/` is a separate clone and is not committed here. To recreate it:

```bash
git clone -b rnd-deployment-gap https://github.com/Eccentr1city/aifm-gap.git
cd aifm-gap
git checkout e5054eb832ecede7e7a14b2e3296b608835c0429
git apply ../dwarkesh/aifm-gap-capability-linked-prep.patch
python3 -m venv .venv          # the repo asks for Python 3.14; 3.13 gives the same results
.venv/bin/pip install -r requirements.txt pytest matplotlib pandas nbformat nbclient ipykernel
PYTHONPATH=. .venv/bin/python -m pytest tests/test_rnd_deployment_gap.py
```

The patch adds `rnd_deployment_prep_by_progress`: the preparation time before a release depends on the
capability of the model being released, so a lab can grow more reluctant as its models become more capable.

## Running

```bash
cd aifm-gap
PYTHONPATH=. .venv/bin/python ../dwarkesh/dwarkesh.py ../dwarkesh/dwarkesh_single.json   # about 6 minutes
```

Then open `dwarkesh/scenario_plots.ipynb` with the `aifm-gap/.venv` kernel and run all cells.

## Notes

- Parameter sets: Daniel's and Eli's August 2026 medians, Daniel's median re-tuned for the authors' Q3.5
  update, and a fast Q3.5 example trajectory. All rules start on 1 December 2026.
- ECI is the model's own straight-line mapping from capability, shifted so the frontier scores 173.5 on
  9 November 2026 (Claude Fable 5.2, Epoch's 19 November 2026 data). The shift changes only the ECI numbers.
- These are single trajectories, not a Monte Carlo over parameter uncertainty.
