# Scripts for the manuscript

These scripts produce every number, figure and table in *Time-step selection
and derivative reconstruction for fractional Adams methods*. Each folder
belongs to one part of the manuscript and writes its raw CSV files in the
layout of the manuscript's `figures/reproducibility` folder.

| Folder | Manuscript item | Driver | Raw output |
|---|---|---|---|
| `relaxation/` | Relaxation work–precision figures (equilibrium and oscillatory forcing) | `relaxation_work.jl` with `oscillatory_work.jl` | `linear-work/`, `forced-work/` |
| | Sampled trajectory errors for oscillatory relaxation (table) | `oscillatory_trajectories.jl` | `forced-relaxation.csv`, `forced-relaxation/` |
| `call-prices/` | European and geometric Asian call price figures | `european_call.jl`, `price_convergence.jl`, `price_timings.jl`, then `reference_refinement.py` | `call-prices/` |
| `graded-meshes/` | Grading tests at the PC threshold (table) | `grading.jl` | `graded-validation/` |
| | Derivative errors under step reductions (figure) | `step_reductions.py` | `graded-validation/step-reductions.csv` |
| `pc-acceptance/` | PC acceptance test (table and appendix) | `acceptance_runs.jl`, with `exact_audit.jl` | `pc-acceptance.csv` |
| `common-grid/` | Trajectory errors on a common set of times (table) | `common_grid_work.jl` | `common-grid.csv`, `geometric-asian/common-grid.csv` |
| `weak-markovian/` | Weak-Markovian kernels across horizons (appendix) | `kernel_horizons.jl` | `weak-markovian-horizons/`, `figure-runs/horizon-diagnostic.csv` |
| | Matched factor time steps (table) | `factor_time.jl` | `factor-time-validation.csv` |
| `european-reference/` | Reference solution of the European Riccati equation (appendix) | `reference_trajectories.jl`, then `pade_bound.jl` | `reference-finance.csv`, `short-horizon-benchmarks/`, `figure-runs/benchmark-T*.csv` |
| `asian-reference/` | Padé reference of the geometric Asian transform (appendix) | `asian_reference.jl` | `geometric-asian/` |

`shared/` holds code used by several folders: the rough Heston model
(`rough_heston.jl`), the Padé approximant of the European Riccati solution
(`european_riccati_pade.jl`), mesh configurations and common-grid errors
(`mesh_comparison.jl`) and the interpolation of reference trajectories
(`reference_interpolation.jl`). `build_tables.py` turns the raw files into
the CSV tables typeset by the manuscript.

## Running everything

From the package root, with the resolved environment archived with the
manuscript (`figures/reproducibility/Manifest.toml`):

```sh
julia --startup-file=no --project=. scripts/run_all.jl RESULTS_DIR SETTINGS_DIR
```

`SETTINGS_DIR` is the manuscript's `figures/reproducibility` folder. The
relaxation drivers measure its settings again, and the call prices use its
refined reference prices. Every timing driver runs on one Julia thread and
reports the arithmetic mean of three runs after one warm-up. Python 3 with
NumPy and SciPy runs `step_reductions.py`, `reference_refinement.py` and
`build_tables.py`.

Each driver can also run alone; its first lines give the command. Scripts
used only for earlier drafts were removed; they remain available at
revision `7e76711`.
