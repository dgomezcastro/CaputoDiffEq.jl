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

The manuscript experiment drivers live in `scripts/`, in one folder per
figure or table. `scripts/README.md` lists each folder, the manuscript item it
produces and its outputs. To regenerate all raw data from the package
checkout, pass a fresh results folder and the manuscript's archived
`figures/reproducibility` folder:

```sh
julia --startup-file=no --project=. scripts/run_all.jl /path/to/results /path/to/Overleaf/figures/reproducibility
```

The reported errors are maxima at each solver's own nodes unless a driver
states otherwise. The timings shown in the manuscript are arithmetic means of
three warmed single-thread runs, excluding compilation, mesh generation and
exponential-kernel setup.
Reference refinements and solver checks are empirical; only the Padé bound
of the European reference and the PC acceptance audit are proved bounds.

AI-assisted review and implementation changes were made with OpenAI Codex.
The paper's Declaration of AI assistance records the current scope of that
work. Julia generates the numerical observations and LaTeX renders the manuscript figures.
The minimum-version `[compat]` bounds, the finer predictor–corrector meshes
in the figure driver, the in-place history updates for vector states, the
`norm` keyword of the adaptive methods and the reorganisation of `scripts/`
were added later with Anthropic's Claude Code.
