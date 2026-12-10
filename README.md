# CaputoDiffEq.jl

Numerical methods for

```math
{}^C D^\alpha u(t)=f(u(t),p,t),\qquad u(0)=u_0,\quad 0<\alpha\le1.
```

The Adams implementations use the Volterra formulation with kernel
`t^(α-1)/gamma(α)`, retaining the entire history and the initial value.
They correspond to the AB1 and AB1–AM2 predictor–corrector methods in
*Variable-step Adams-type schemes for fractional ODEs*.

## Basic use

The package requires Julia 1.10 or later. `Project.toml` declares the minimum
compatible versions of Julia and of every dependency, not the versions used
for a particular run. On 18 November 2026 the regression suite passed on
Julia 1.10.13, 1.11.9, 1.12.7, 1.13.3 and 1.13.4 with the newest admissible
dependencies, and on Julia 1.10.13 with every dependency pinned to its
declared minimum. Lower bounds older than those in `Project.toml` were not
tested. `Manifest.toml` is not tracked in this repository: the resolved
environment behind the manuscript's figures is archived with the paper, in
its `figures/reproducibility/` directory.

Development currently uses Julia 1.13.4. With Juliaup, select that release
for this checkout:

```sh
juliaup add 1.13.4
juliaup override set 1.13.4
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Run the override command from the repository directory. It selects Julia for
this checkout without changing the global default. To run checks without a
directory override, use `julia +1.13.4 --project=. -e 'using Pkg; Pkg.test()'`.
Figure-generation scripts are separate from the test suite.

```julia
using CaputoDiffEq

f(u, p, t) = p - u
prob = CaputoODEProblem(f, 2.0, 0.6, 1.0, 1.0)
sol = solve(prob, PredictorCorrector(0.03))
@assert sol.t[end] == prob.T  # the final interval is shortened if needed
```

`f` is out of place: it returns a scalar or an array with the same shape as
`u0`. Real, complex, and vector states are supported. Integer initial data
are promoted to floating point. The parameter argument is passed through
unchanged. Solvers reject invalid orders, time steps, grids, and nonfinite
states. At `T=0` they return the initial value without calling `f`.

## Prescribed and graded grids

The same solvers accept strictly increasing vectors starting at zero and
ending at `T`:

```julia
N = 256
r = (1 + prob.α) / prob.α
mesh = prob.T .* (collect(0:N) ./ N) .^ r
pc = solve(prob, PredictorCorrector(mesh))
ab1 = solve(prob, ExplicitEuler(mesh))
```

The corrector includes every earlier right-hand-side value and uses the
AB1 predictor only at the new node. The new-node weight is
`h^α/gamma(α+2)`. Uniform-grid lag weights are cached; nonuniform-grid
weights use formulas designed to avoid cancellation for short old cells.
Direct history summation costs `O(N^2)` work and `O(N*d)` stored state for
an `N`-step, `d`-component problem.

For a state stored in an `Array`, each step computes the weights of every
history cell once and applies them to all components in a single in-place
pass. Independent scalar equations on a common mesh can therefore be solved
as one vector problem: every weight is computed once rather than once per
equation, and each component reproduces its separate scalar solution
exactly, because it sees the same floating-point operations in the same
order. This matters most on nonuniform and adaptive meshes, where the
weights cannot be reused between steps:

```julia
# The equations D^α u_j = a_j - u_j for j = 1, 2, solved as one problem.
stacked = CaputoODEProblem((u, p, t) -> p .- u, zeros(2), 0.6, 1.0, [1.0, 2.0])
sol = solve(stacked, PredictorCorrector(mesh))
```

## Adaptive controllers

```julia
alg = PredictorCorrectorAdaptive(α=prob.α, ε=1e-3,
                                dtmax=0.05, n_max=100_000)
sol = solve(prob, alg)
```

`ExplicitEulerAdaptive` and `PredictorCorrectorAdaptive` implement the
paper's explicit history-based controllers. The original `Adaptative`
spellings remain aliases for compatibility. `initial_indicator` can supply
`norm(f_u(u0,0)*f(u0,0))/gamma(α+1)` directly; otherwise a centred directional
difference estimates it. If the right-hand side is defined only on a
restricted state domain, supply this indicator to avoid finite-difference
evaluations outside that domain.

The keyword `norm` sets the norm in which both controllers measure their
indicators, and in which `initial_indicator` is understood. The default is
`LinearAlgebra.norm`, the Euclidean norm, which is `abs` for a scalar
state. For a vector state, a weighted norm lets the components that matter
most control the step. For example, if a quantity of interest is
`sum(c .* u)`, the weighted norm `x -> sum(abs.(c) .* abs.(x))` bounds the
change of that quantity caused by a change `x` of the state:

```julia
c = [1.0, 0.01]
alg = PredictorCorrectorAdaptive(α=0.6, ε=1e-3, dtmax=0.05,
                                 norm=x -> sum(abs.(c) .* abs.(x)))
```

Scaling the norm by a constant is equivalent to dividing `ε` by it.

**`ε` is an indicator scale, not a proved global error bound.**
For example, the uncapped controller can miss `f(u,p,t)=t` because its
startup indicator vanishes. Zero indicators impose no restriction other
than `dtmax` and the final time. Refine a finite maximum-step cap in
convergence studies. Exceeding `n_max` accepted steps or reaching a step
that cannot advance time raises an error; a partial trajectory is not
silently returned as a completed solution.

The excluded file `explicit_Euler_adaptative_extrapolation.jl` is an old,
unvalidated prototype. It is not loaded or part of the supported API.

## Exponential-kernel approximations

`WeakLocal(approximation, CaputoDiffEq.IMEXEuler(dt))` and
`WeakLocal(approximation, ode_algorithm)` for OrdinaryDiffEq algorithms solve
the system associated with a finite exponential kernel. Its factors start at zero and the
reconstructed state is `u0 + sum(w[n]*factor[n])`. There are two distinct
errors: approximation of the fractional kernel and time integration of
the factor system. Refining the ODE time step alone cannot eliminate a
fixed-kernel error plateau. `IMEXEuler` updates the factors of an `Array`
state in place, so stacked scalar equations again reproduce their separate
solutions exactly.

For `1/2 < α < 1`, the practical Bayer–Breneis preset uses the problem's
horizon and selects the Gaussian order and interval count:

```julia
approximation = WeakLocalApproximationBB2023(prob.α, 255; T=prob.T)
@show approximation.m approximation.n length_of_basis(approximation)
sol = solve(prob, WeakLocal(approximation, CaputoDiffEq.IMEXEuler(prob.T / 1024)))
```

Here `255` targets **positive-rate nodes**, not total factors. Rounding the
recommended `m,n` gives `m*n` positive-rate nodes plus one zero-rate mode;
the interval formula retains the requested positive-node target. Always
report `length_of_basis(approximation)`. For example, target 255 gives
257 factors at `α=0.6`, but 253 factors at `α=0.75`. Target 21 gives
22 and 21 factors, respectively. The
two-argument constructor defaults to `rule=:practical, optimize_zero=true`.
The interval prescription follows Section 4.2 and the zero-mode weight
minimises the kernel's full `L²(0,T)` error with all other nodes and weights
fixed, as recommended in Remark 2.14 of
[Bayer and Breneis (2023)](https://www.wias-berlin.de/people/bayerc/files/breneis_21.pdf).
This choice also matches the integrated kernel mass up to numerical rounding.
The practical parameter prescription is empirical; it does not guarantee
a requested solution accuracy or a global convergence order.

`T` must be finite and positive. Changing the horizon rescales rates by
`1/T` and weights by `T^(α-1)` relative to the unit-horizon rule; both are
necessary for the fractional kernel. The three-argument call
`WeakLocalApproximationBB2023(α,m,n)` retains its previous unit-horizon
behaviour, with `rule=:legacy` and an unoptimised zero mode. To specify
`m,n` while using the practical rule, pass `T=T, rule=:practical` explicitly.
`optimize_zero=false` disables only the zero-mode adjustment. These are
presets for the strong Gaussian kernel construction in the cited paper.

Large rates can make the factor ODE stiff. For accurate finite-factor
solutions use a stiff OrdinaryDiffEq algorithm and check tolerance
refinement; explicit methods such as `Tsit5()` can require extremely small
steps. ODE tolerances control auxiliary factors, so also check the weighted
physical solution. IMEX Euler treats decay implicitly but still requires
time-step refinement.

`WeakLocalApproximationJaber2019` fits the squared kernel error on
`[1e-5,T]` by default, excluding the singular origin. That truncated fit
must not be reported as a full `L²(0,T)` error.

## Experimental Volterra Runge–Kutta method

`RKSchemeLubichExample13(dt)` retains the historical API name for an
`α=1/2` tableau. Its implementation uses the normalised Caputo kernel,
the actual local step to power `α`, and piecewise-linear history evaluated
at each stage time. Exact constant and affine forcing checks pass; no
high-order global convergence claim is made for this combination.

## Checks and manuscript figures

Run the headless suite with

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

It checks exact quadrature moments, nonzero initial states, nonuniform and
shortened final intervals, time/parameter passing, real/complex/vector
states, convergence against exact solutions, and adaptive termination
failures. Independent full-time kernel integrals also reproduce the practical
`L²` errors in Bayer–Breneis Table 2 at `H=0.1`, `T=1`, and 16/64 positive
nodes within `2e-6`. These regression checks complement the mathematical analysis;
they do not prove the adaptive estimator reliable.

The manuscript experiment drivers live in `scripts/`. To regenerate the CSV
inputs for all eight LaTeX figures and all eight numerical tables, pass the
Overleaf reproducibility directory from the package checkout.

```sh
julia --project=. scripts/manuscript_data.jl /path/to/Overleaf/figures/reproducibility
```

The manuscript builds the figures with PGFPlots and reads the table CSVs
with PGFPlotstable and booktabs. To rebuild only the eight table CSVs from
existing raw measurements, run
`python3 scripts/manuscript_tables.py /path/to/Overleaf/figures/reproducibility`.
The exporter uses the Python standard library. For the Asian application, pass the same `geometric-asian/`
output directory to the two experiment drivers:

```sh
julia --project=. scripts/geometric_asian_ode.jl /path/to/Overleaf/figures/reproducibility/geometric-asian
julia --project=. scripts/geometric_asian_price_convergence.jl /path/to/Overleaf/figures/reproducibility/geometric-asian
```

The first compares the nonautonomous Riccati equation at `w=0`, `zeta=i`
against a diagonal Padé reference at three horizons. The second measures
error, total accepted intervals and full pricing time for a one-year call
on the continuously monitored geometric average with spot and strike 100.
It writes the reference refinements separately from the plotted valuations.
Run `scripts/european_price_convergence.jl` with the sibling `european/` output
directory for the corresponding European call, including a constant-variance
Black–Scholes check. Both calls use the same model, strike and maturity.
The earlier multi-strike price sweep remains available in `geometric_asian.jl`.

`forced_relaxation.jl` takes the Overleaf reproducibility directory and compares
adaptive, uniform and power-graded PC on a half-order relaxation equation
driven by `sin(4 atan(40(t-10)))`. It compares the affine trajectories at
equal interval counts against a separately integrated resolvent convolution.
The common sampling grid resolves the rapid oscillations and the initial
square-root term. The CSV files record a step-response check of the reference,
the effect of refining the sampling grid and independent three-horizon
work–precision curves. At half order the 21- and 253-factor runs use the
Abi Jaber geometric kernels.

Figure 2 uses a median solve-time budget of 0.1 seconds for all eight methods.
Run `julia --project=. scripts/forced_work_precision.jl /path/to/Overleaf/figures/reproducibility`.
The three benchmark CSVs in `forced-work/` contain the measured runs shown
in both panels. The accompanying timing trials record the three individual
solve times for each setting tested, including the points used to locate the
time limit. Kernel fitting and reference quadrature are outside the timings.

For the initial short-horizon Riccati curves and the cap-sensitivity checks, run
`julia --project=. scripts/short_horizon_adaptive.jl /path/to/Overleaf/figures/reproducibility`.
At each horizon each controller halves the indicator scale until it first
accepts at least 512 intervals. The step cap is
`min(1,T)*sqrt(epsilon)`. The `adaptive-short/` CSVs contain the plotted
observations and the comparisons with the absolute and infinite caps. The
standalone run reads the European reference grids from
`short-horizon-benchmarks/` in the Overleaf archive. The full manuscript
driver uses the reference grids it generates in the same run.

To extend the European and geometric Asian transform curves in Figures 3 and 5, run
`julia --project=. scripts/transform_work_precision.jl /path/to/Overleaf/figures/reproducibility`.
The driver keeps the baseline records from `figure-runs/`, `geometric-asian/`,
and `adaptive-short/`. It refines every curve whose last measured solve
takes less than 0.15 s and saves the combined plot inputs in `transform-work/`,
along with the three warmed times for every new setting and the Padé evaluation checks.

For the standalone grading, common-grid,
factor, and reference checks, set `CAPUTO_RESULTS_DIR` to the same Overleaf
reproducibility directory to find stored inputs and route outputs.

To regenerate the raw linear and European observations at one horizon:

```sh
julia --project=. scripts/paper_figures.jl /path/to/results
```

The driver uses the public package API. It specifies the linear experiment
(`α=0.6`, `T=20`, `u0=0`) and the fractional Riccati experiment (`α=0.75`,
`T=20`, `u0=0`, `ξ=1`, `ρ=-0.64`, `ν=0.39`, `κ=1.15`). The linear reference
uses the Mittag–Leffler function. The Riccati reference uses two refined
graded predictor–corrector grids and records their difference; this is an
empirical reference check, not a certified error bound.

The weak-Markovian benchmark curves use the practical preset with positive-node
targets 21 and 255. Their actual factor counts are 22 and 257 for the linear
problem, and 21 and 253 for the Riccati problem. Both use identical IMEX time
grids; the larger-factor curve is not claimed to be a fully converged solution.

The reported errors are maxima at each solver's own nodes. Timings are
medians of three warmed runs, excluding compilation and exponential-kernel
setup; setup time is recorded separately. Both adaptive comparisons use
`dtmax=sqrt(ε)`. The trajectory figure separately shows the uncapped
predictor–corrector controller. `CAPUTO_TIMING_REPEATS` and
`CAPUTO_REFERENCE_N` override the number of repetitions and the coarse
reference resolution (the default is 32768; the fine grid uses twice that).
`CAPUTO_FINAL_TIME` changes the final time for both problems (default: 20).
Prescribed-grid methods use `N = 64, 128, 256, 512, 1024` intervals. The
uniform and graded predictor–corrector runs also use the mesh sizes listed in
`CAPUTO_PC_EXTRA_N` (default: `2048,4096`), so that their error–time curves
cover a wider range of solve times; an empty value disables them. The
reference default keeps the refinement difference below 5% of the smallest
displayed Riccati error for these finer meshes. Setting
`CAPUTO_REFERENCE_N=8192 CAPUTO_PC_EXTRA_N=` restores the earlier five-mesh
configuration.
The output includes data, source/driver hashes, Julia and hardware details,
the resolved Julia environment, kernel `L¹` errors, and the reference-refinement difference. The old notebooks are exploratory
records and do not contain all methods or the finance driver used in the
paper's original graphics.

A separate study compares practical weak-Markovian factor budgets, retaining
the legacy kernel as a background diagnostic
at `T=0.1, 1, 20`:

```sh
julia --project=. scripts/weak_markovian_horizons.jl /path/to/horizon-results
```

It separates finite-factor solution error, IMEX time-integration error, and
total error on a common uniform grid, and reports absolute and relative
kernel `L¹` errors. Both factor references use stiff ODE solvers in weighted
physical coordinates, with exact Jacobians, tighter-tolerance checks and an
independent stiff solver. A Float64 spectral calculation is recorded only
as a diagnostic: large decay-rate ranges can make it inaccurate. The
practical kernels use the requested horizon and optimised zero mode;
legacy kernels retain their unit-horizon parameters. Source hashes and
reference checks are saved with the results. The Riccati references are
regenerated at the resolution of `paper_figures.jl` (`CAPUTO_REFERENCE_N`,
default 32768, with a fine grid of twice that). The main diagnostic plot shows
both practical factor budgets; target 127 provides an intermediate check and
time-refinement.csv compares target 255 at 1024/4096 IMEX steps on common nodes.
The paper's earlier baseline
figures, data and source snapshot are preserved in its
`figures/reproducibility/baseline-fixed-kernel/` archive.
Short-horizon full comparisons can also be generated with
`CAPUTO_FINAL_TIME=0.1` or `CAPUTO_FINAL_TIME=1` and `paper_figures.jl`.

AI-assisted review and implementation changes were made with OpenAI Codex.
The paper's Declaration of AI assistance records the current scope of that
work. Julia generates the numerical observations and LaTeX renders the manuscript figures.
The minimum-version `[compat]` bounds and the finer predictor–corrector
meshes in the figure driver were added later with Anthropic's Claude Code.
