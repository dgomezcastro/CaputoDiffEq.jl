# European and geometric Asian call prices in the rough Heston model.
#
# One price needs the Riccati solutions for all transform arguments of its
# Fourier rule. They are independent, so they are solved together as one
# vector Caputo problem on a common mesh: each step computes its quadrature
# weights once for all arguments. Each component performs the operations of a
# scalar solve in the same order, so on a prescribed mesh the price equals
# that of separate scalar solves exactly. The adaptive methods choose the
# common mesh with a weighted norm, whose weights are the moduli of the
# weights of the moments in the discretised price.
include(joinpath(@__DIR__, "..", "shared", "rough_heston.jl"))
using LinearAlgebra, Statistics

const STRIKE = 100.0
const PRICE_MATURITIES = (0.1, 1.0, 20.0)
const EUROPEAN_CALL = (; name = "european", known_forward = true, folder = "european")
const ASIAN_CALL = (; name = "asian", known_forward = false, folder = "geometric-asian")

price_directory(dir, T) = joinpath(dir, "T" * (isinteger(T) ? string(Int(T)) : string(T)))

# Fourier cutoffs validated for each payoff and maturity.
function price_cutoff(T, contract)
    T == 0.1 && return 128
    T == 1 && return 32
    T == 20 && return contract.known_forward ? 4 : 8
    throw(ArgumentError("choose a validated Fourier cutoff for T=$T"))
end

# Riccati right-hand sides for all transform arguments w, with u(0)=0. For the
# European transform F_w(u) = (w^2-w)/2 + (rho nu w - kappa) u + (nu u)^2/2.
# The Asian transform replaces w by z(t) = zeta t/T.
european_rhs(u, p, t) = @. p.a + p.b * u + (p.nu * u)^2 / 2
function asian_rhs_all(u, p, t)
    z = p.slope .* t
    return @. (z^2 - z) / 2 + (p.rho * p.nu * z - p.kappa) * u + (p.nu * u)^2 / 2
end

"""
The transform arguments and price weights of a Gauss–Legendre rule with
`order` nodes on [0,1], [1,2], ..., [cutoff/2, cutoff], and the vector problem
for their Riccati solutions. The price is
`discount * (forward + sum(real(weights .* moments)))`.
"""
function call_plan(contract, T, order, cutoff; model = ASIAN)
    ispow2(cutoff) || error("Fourier cutoff must be a positive power of two")
    edges = [0; 2 .^ (0:trailing_zeros(cutoff))]
    # The Asian forward needs the first moment. For the European call the
    # forward is known, so only the contour arguments are solved.
    exponents = contract.known_forward ? ComplexF64[] : ComplexF64[1]
    weights = contract.known_forward ? ComplexF64[] : ComplexF64[model.spot]
    k = log(STRIKE / model.spot)
    for (lo, hi) in zip(edges, Iterators.drop(edges, 1))
        nodes, gauss_weights = gauss(order, lo, hi)
        append!(exponents, 0.5 .+ im .* nodes)
        for (v, weight) in zip(nodes, gauss_weights)
            push!(weights, -sqrt(model.spot * STRIKE) * weight * cis(-v * k) / (pi * (0.25 + v^2)))
        end
    end
    u0 = zeros(ComplexF64, length(exponents))
    if contract.known_forward
        a = @. (exponents^2 - exponents) / 2
        b = @. model.rho * model.nu * exponents - model.kappa
        problem = CaputoODEProblem(european_rhs, u0, model.alpha, T, merge(model, (; a, b)))
        # Coefficient of t^alpha in F_w(u_w(t)): (dF/du)(0) F_w(0) / Gamma(1+alpha).
        startup = @. a * b / gamma(1 + model.alpha)
        drift_time = T
    else
        problem = CaputoODEProblem(asian_rhs_all, u0, model.alpha, T,
                                   merge(model, (; slope = exponents ./ T)))
        startup = zero(u0)
        drift_time = T / 2
    end
    # A change x of the Riccati states changes the price by about the sum of
    # |weight_j M_j| |x_j|, and |M_j| is of order one. Measure states with the
    # weights relative to the spot price.
    scale = abs.(weights) ./ model.spot
    pricing_norm(x) = sum(scale[j] * abs(x[j]) for j in eachindex(scale, x))
    forward = contract.known_forward ? model.spot * exp(model.rate * T) : 0.0
    return (; T, contract, model, exponents, weights, problem, drift_time, scale,
            norm = pricing_norm, initial_indicator = pricing_norm(startup),
            forward, discount = exp(-model.rate * T))
end

"""Moments exp(w r_f t_d + int_0^T [V0 F_w(u_w) + kappa theta u_w] dt) by the trapezoidal rule."""
function rough_heston_moments(plan, sol)
    p, f = plan.problem.p, plan.problem.f
    function integrand(i)
        u, F = sol.u[i], f(sol.u[i], p, sol.t[i])
        return @. p.v0 * F + p.kappa * p.theta * u
    end
    total = zeros(ComplexF64, length(plan.exponents))
    previous = integrand(1)
    for i in 2:length(sol.t)
        current = integrand(i)
        step = sol.t[i] - sol.t[i-1]
        @. total += (current + previous) * step / 2
        previous = current
    end
    return @. exp(plan.exponents * p.rate * plan.drift_time + total)
end

"""Solve all Riccati equations of `plan` with `algorithm` and return the call price."""
function call_value(plan, algorithm)
    sol = solve(plan.problem, algorithm)
    last(sol.t) == plan.T || error("the solve did not reach T")
    moments = rough_heston_moments(plan, sol)
    payoff = plan.forward
    for j in eachindex(plan.weights, moments)
        payoff += real(plan.weights[j] * moments[j])
    end
    call = plan.discount * payoff
    isfinite(call) || throw(DomainError(call, "nonfinite call price"))
    # No-arbitrage bounds: a call is worth at most the spot price, and a
    # European call at least its discounted intrinsic value. A coarse mesh
    # can return a finite price outside these bounds; it counts as failed.
    lower = plan.contract.known_forward ? max(plan.model.spot - STRIKE * plan.discount, 0.0) : 0.0
    lower <= call <= plan.model.spot ||
        throw(DomainError(call, "call price outside the no-arbitrage bounds"))
    return (; call, steps = length(sol.t) - 1)
end

uniform_step(T, n) = (h = T / n; n * h < T ? nextfloat(h) : h)
graded_grid(T, n, r) = T .* ((0:n) ./ n) .^ r

const PRESCRIBED_METHODS = ("AB1 uniform", "AB1 graded", "PC uniform", "PC threshold", "PC graded")
const ADAPTIVE_METHODS = ("AB1 adaptive", "PC adaptive")

"""
The algorithm for one method and setting: an interval count for a prescribed
mesh or an IMEX Euler grid, and the indicator scale δ for an adaptive mesh.
"""
function pricing_algorithm(plan, method, setting, kernels)
    T, α = plan.T, plan.model.alpha
    graded = (1 + α) / α
    method == "AB1 uniform" && return ExplicitEuler(uniform_step(T, setting))
    method == "AB1 graded" && return ExplicitEuler(graded_grid(T, setting, 1 / α))
    method == "PC uniform" && return PredictorCorrector(uniform_step(T, setting))
    method == "PC threshold" && return PredictorCorrector(graded_grid(T, setting, graded / 2))
    method == "PC graded" && return PredictorCorrector(graded_grid(T, setting, graded))
    if method in ADAPTIVE_METHODS
        constructor = method == "PC adaptive" ? PredictorCorrectorAdaptive : ExplicitEulerAdaptive
        return constructor(; α, ε = setting, dtmax = min(T, 1) * sqrt(setting) / 4,
                           n_max = 10_000, initial_indicator = plan.initial_indicator,
                           norm = plan.norm)
    end
    return WeakLocal(kernels[method], CaputoDiffEq.IMEXEuler(T / setting))
end

"""The two weak-Markovian kernels at maturity T, keyed by method name."""
function pricing_kernels(T; model = ASIAN)
    kernels = Dict{String,Any}()
    for target in (21, 255)
        kernel = WeakLocalApproximationBB2023(model.alpha, target; T, rule = :practical)
        kernels["Weak-Markovian $(length_of_basis(kernel))"] = kernel
    end
    return kernels
end
