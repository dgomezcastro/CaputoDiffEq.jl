# CaputoDiffEq.jl

Julia solvers for ordinary differential equations with a Caputo derivative,

```math
{}^C\!D^\alpha u(t) = f(u(t), p, t), \qquad u(0) = u_0, \qquad 0 < \alpha \le 1,
```

written in Volterra form,

```math
u(t) = u_0 + \int_0^t K_\alpha(t-s)\, f(u(s), p, s)\, \mathrm{d}s,
\qquad K_\alpha(t) = \frac{t^{\alpha-1}}{\Gamma(\alpha)} .
```

The package provides

- **fractional Adams methods** on arbitrary meshes: the explicit Adams–Bashforth
  rule (AB1) and the AB1–AM2 predictor–corrector (PC) of Diethelm, Ford and
  Freed, with exact product-integration weights on nonuniform meshes;
- **uniform, prescribed and adaptive meshes**, including power-graded meshes
  and two adaptive step-size controllers with a selectable norm;
- **scalar, complex and vector states**; independent equations can be solved
  as one vector problem that shares the quadrature weights;
- **weak-Markovian methods**, which replace the kernel by a sum of
  exponentials (Bayer–Breneis and Abi Jaber rules) and integrate the
  resulting system by IMEX Euler or any OrdinaryDiffEq solver.

The methods, their analysis and the numerical experiments are described in
the manuscript *Time-step selection and derivative reconstruction for
fractional Adams methods* by David Gómez-Castro. The drivers for all of its
figures and tables are in [`scripts/`](scripts/README.md).

## Installation

CaputoDiffEq.jl requires Julia 1.10 or later. It is not registered; add it
from GitHub:

```julia
using Pkg
Pkg.add(url = "https://github.com/dgomezcastro/CaputoDiffEq.jl")
```

## Quick start

```julia
using CaputoDiffEq

# Fractional relaxation D^α u = 1 - u, u(0) = 0, with α = 0.6 on [0, 20].
f(u, p, t) = 1 - u
prob = CaputoODEProblem(f, 0.0, 0.6, 20.0)

sol = solve(prob, PredictorCorrector(20 / 1024))   # uniform step
sol.t[end], sol.u[end]                             # (20.0, 0.9216...)
```

`CaputoODEProblem(f, u0, α, T[, p])` defines the problem on `[0, T]`. The
right-hand side `f(u, p, t)` is out of place: it returns a number, or an array
with the shape of `u0`. The parameter `p` is passed through unchanged. A
solution `sol` holds the mesh `sol.t` and the nodal values `sol.u`.

## Methods

| Algorithm | Method |
|---|---|
| `ExplicitEuler(mesh)` | AB1: the right-hand side is constant on each cell |
| `PredictorCorrector(mesh)` | AB1–AM2 predictor–corrector: AB1 predicts the new value, AM2 integrates the piecewise linear interpolant |
| `ExplicitEulerAdaptive(; α, ε, dtmax, ...)` | AB1 with an adaptive step-size controller |
| `PredictorCorrectorAdaptive(; α, ε, dtmax, ...)` | PC with an adaptive step-size controller |
| `WeakLocal(kernel, CaputoDiffEq.IMEXEuler(dt))` | weak-Markovian method with IMEX Euler |
| `WeakLocal(kernel, ode_algorithm)` | weak-Markovian method with an OrdinaryDiffEq solver |
| `RKSchemeLubichExample13(dt)` | experimental Volterra Runge–Kutta tableau for α = 1/2 |

Both Adams methods keep the full history and the initial value. The new-node
weight of the corrector is `h^α / Γ(α + 2)`. Direct history summation costs
`O(N²)` operations for `N` steps; on a uniform mesh the weights are computed
once and reused at equal lags. The `Adaptative` spellings of the adaptive
constructors remain as aliases.

## Meshes

A scalar `dt` gives a uniform mesh whose last step is shortened to end at `T`.
A vector gives a prescribed mesh; it must start at `0`, increase strictly and
end at `T`.

The solution of a Caputo equation is usually singular at `t = 0`: the
right-hand side along the solution varies like `t^α` near zero. The
power-graded mesh `t_n = T (n/N)^r` concentrates steps there. For this
generic behaviour, PC attains its full nodal order `1 + α` when
`r ≥ (1 + α)/(2α)`; fractional relaxation shows that a smaller exponent
loses this order.

```julia
α, T, N = prob.α, prob.T, 256
r = (1 + α) / (2α)
mesh = T .* ((0:N) ./ N) .^ r

pc = solve(prob, PredictorCorrector(mesh))
ab1 = solve(prob, ExplicitEuler(mesh))
```

## Adaptive step-size control

```julia
alg = PredictorCorrectorAdaptive(α = prob.α, ε = 1e-3, dtmax = 0.25)
sol = solve(prob, alg)
length(sol.t) - 1                                  # number of accepted steps
```

The AB1 controller limits the variation of the right-hand side on each step;
the PC controller uses its first and second divided differences. Each step
is also capped by `dtmax` and by the remaining time. The first step uses the
indicator `q0 = norm(∂f/∂u(u0, 0) f(u0, 0)) / Γ(1 + α)`, which is estimated by
a finite difference unless `initial_indicator` supplies it. Supply it when
`f` is defined only on a restricted set of states.

> [!IMPORTANT]
> `ε` is an indicator scale, not a guaranteed error bound. An indicator can
> vanish: for `f(u, p, t) = t` and `u0 = 0` the uncapped controller steps
> directly to `T`. Use a finite `dtmax` and refine it together with `ε` in
> convergence studies. A run that exceeds `n_max` accepted steps, or cannot
> advance time, raises an error instead of returning a partial trajectory.

The keyword `norm` sets the norm in which the indicators are measured. The
default is `LinearAlgebra.norm`, the Euclidean norm (`abs` for a scalar). For
a vector state, a weighted norm lets the components that matter most for a
quantity of interest control the step. If that quantity is `sum(c .* u)`,
the norm `x -> sum(abs.(c) .* abs.(x))` bounds its change. Scaling the norm by
a constant is equivalent to dividing `ε` by it.

## Systems and stacked equations

Vector states are updated in place: each step computes the weight of every
history cell once and applies it to all components. Independent scalar
equations can therefore be solved together on one mesh. Each weight is then
computed once instead of once per equation, which matters most on graded and
adaptive meshes, where the weights cannot be reused between steps. Each
component repeats the floating-point operations of its scalar solve, so the
results are identical to separate solves.

```julia
# D^α u_j = a_j - u_j for three values of a_j, solved as one problem.
a = [0.5, 1.0, 2.0]
stacked = CaputoODEProblem((u, p, t) -> p .- u, zeros(3), 0.6, 20.0, a)
sol = solve(stacked, PredictorCorrector(mesh))
sol.u[end] ≈ a .* pc.u[end]                        # true, by linearity
```

The manuscript prices European and geometric Asian options in the rough
Heston model this way, solving the Riccati equations of all Fourier
arguments of one price as a single system. Its adaptive runs use the norm
weighted by the quadrature weights of the price.

## Weak-Markovian approximations

`WeakLocal(approximation, solver)` replaces `K_α` by a finite sum of decaying
exponentials and solves the resulting system of ordinary differential
equations. The error has two parts, from the kernel and from the time
integration; refining the time step alone cannot remove the first.

```julia
kernel = WeakLocalApproximationBB2023(prob.α, 255; T = prob.T)
length_of_basis(kernel)                            # 257 exponentials at α = 0.6
sol = solve(prob, WeakLocal(kernel, CaputoDiffEq.IMEXEuler(prob.T / 1024)))
```

- `WeakLocalApproximationBB2023(α, target; T)` is the practical Gaussian
  rule of Bayer and Breneis (2023, Section 4.2) for `1/2 < α < 1`. `target`
  counts the exponentials with positive rate. The rule rounds the number of
  Gaussian nodes, so always report `length_of_basis(kernel)`. The weight of
  the zero-rate term minimises the kernel's `L²(0, T)` error (their
  Remark 2.14); `optimize_zero = false` turns this off. The three-argument
  form `WeakLocalApproximationBB2023(α, m, n)` keeps the original
  unit-horizon rule.
- `WeakLocalApproximationJaber2019(α, N, T[, r])` uses geometrically spaced
  rates (Abi Jaber, 2019). Without `r`, it fits the squared kernel error on
  `[1e-5, T]`, which excludes the singular origin.

The rates can make the system stiff. `IMEXEuler` treats the decay implicitly;
with OrdinaryDiffEq, prefer a stiff solver and check the solution as the
tolerances are refined.

## Riemann–Liouville integrals

`RLIntegral_generalized_piecewise_linear(α, T, t, values)` integrates the
piecewise linear interpolant of nodal data against `K_α(T - s)`, with weights
that avoid cancellation on short cells far from `T`.
`RLIntegral_generalized_piecewise_constant(α, T, t, values)` uses instead the
mean of the two endpoint values on each cell.
`RLIntegral_piecewise_linear`, `RLIntegral_piecewise_constant`,
`RLIntegral_piecewise_linear_uniform_mesh` and
`RLIntegral_piecewise_linear_of_function` are convenience forms.

## Reproducing the manuscript

[`scripts/README.md`](scripts/README.md) lists one folder per figure, table or
appendix, with its driver and outputs. From the package root, with the Julia
environment archived with the manuscript,

```sh
julia --startup-file=no --project=. scripts/run_all.jl RESULTS_DIR SETTINGS_DIR
```

regenerates every raw data file; `SETTINGS_DIR` is the manuscript's
`figures/reproducibility` folder. The timings in the manuscript are
arithmetic means of three single-thread runs after one warm-up, on an Apple
M4 Max with Julia 1.13.4.

## Tests

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

The tests check quadrature moments, exact solutions, nonuniform and
shortened meshes, real, complex and vector states, stacked solves against
separate scalar solves, the adaptive controllers and their norm, and the
published `L²` errors of the Bayer–Breneis kernels. They were last run with
Julia 1.13.4. `src/ODEs/adaptative/explicit_Euler_adaptative_extrapolation.jl`
is an unvalidated prototype; it is not loaded and not part of the API.

## Citing

If you use CaputoDiffEq.jl, please cite the package and the manuscript
above:

```bibtex
@software{GomezCastroCaputoDiffEq,
  author = {Gómez-Castro, David},
  title  = {{CaputoDiffEq.jl}},
  year   = {2026},
  url    = {https://github.com/dgomezcastro/CaputoDiffEq.jl}
}
```

## License and acknowledgements

CaputoDiffEq.jl is released under the [MIT License](LICENSE).

Parts of the implementation, tests and experiment drivers were developed
with AI assistance: OpenAI Codex and, later, Anthropic's Claude Code. The
manuscript's declaration of AI assistance records the scope of that work.
Scientific verification and responsibility rest with the author.
