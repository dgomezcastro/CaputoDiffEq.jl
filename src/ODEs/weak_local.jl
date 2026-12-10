"""
A sum-of-exponentials approximation is represented by zero-initialised
factors z_n' = -γ_n z_n + f(u0 + Σ c_j z_j,p,t). The initial state u0 is
kept outside the decaying factors, exactly as in the Volterra equation.
"""
abstract type WeakLocalODEAlgorithm end

using DiffEqBase, OrdinaryDiffEq
import SciMLBase

struct WeakLocal{Approximation<:WeakLocalApproximation,Solver} <: CaputoOrdinaryDiffEqAlgorithm
    weak_local_approximation::Approximation
    ode_solver::Solver
end

"""IMEX Euler: implicit exponential decay and explicit nonlinear forcing."""
struct IMEXEuler{T<:Real} <: WeakLocalODEAlgorithm
    dt::T
    function IMEXEuler(dt::Real)
        _validate_step(dt)
        return new{typeof(float(dt))}(float(dt))
    end
end
export IMEXEuler

function _weak_weights(prob, approximation)
    isapprox(prob.α, approximation.α) ||
        throw(ArgumentError("α in the problem and kernel approximation must match"))
    c, rates = weights(approximation)
    isempty(c) && throw(ArgumentError("the kernel approximation must have at least one factor"))
    length(c) == length(rates) || throw(DimensionMismatch("weights and rates must have the same length"))
    all(x -> x isa Real && isfinite(x) && x >= 0, c) ||
        throw(ArgumentError("kernel weights must be finite and nonnegative"))
    all(x -> x isa Real && isfinite(x) && x >= 0, rates) ||
        throw(ArgumentError("kernel rates must be finite and nonnegative"))
    return c, rates
end

"""
One IMEX Euler update of a factor, `z ← (z + h g)/decay`, followed by
`value ← value + weight z`. A factor stored in an `Array` is updated in place,
in one pass over its components with the same floating-point operations.
"""
function _imex_factor(factor, value, h, g, decay, weight)
    factor = (factor + h * g) / decay
    value += weight * factor
    return factor, value
end
function _imex_factor(factor::Array, value::Array, h, g, decay, weight)
    @inbounds @simd for k in eachindex(factor, value, g)
        z = (factor[k] + h * g[k]) / decay
        factor[k] = z
        value[k] += weight * z
    end
    return factor, value
end

function solve(prob::CaputoODEProblem, alg::WeakLocal{A,<:IMEXEuler}) where {A}
    c, rates = _weak_weights(prob, alg.weak_local_approximation)
    t = _time_grid(prob.T, alg.ode_solver.dt)
    length(t) == 1 && return CaputoODESolution([_copy_state(prob.u0)], t)
    u0, g = _initial_state_data(prob, t[1])
    u = Vector{typeof(u0)}(undef, length(t))
    u[1] = _copy_state(u0)
    factors = [zero(eltype(c)) * u0 for _ in eachindex(c)]
    for j = 2:length(t)
        h = t[j] - t[j - 1]
        value = _copy_state(u0)
        for n in eachindex(c)
            factors[n], value = _imex_factor(factors[n], value, h, g, 1 + h * rates[n], c[n])
        end
        u[j] = _check_finite_state(value, "weak-local solution at t=$(t[j])")
        g = _rhs(prob, u[j], t[j])
    end
    return CaputoODESolution(u, t)
end

"""
    solve(prob, WeakLocal(approximation, ode_algorithm); reltol=1e-8, abstol=1e-8, kwargs...)

Solve the finite-factor ODE system with OrdinaryDiffEq. Kernel error and
ODE discretisation error are distinct. Scalar, complex and array-valued
physical states are supported; arrays are flattened only inside the ODE.
"""
function solve(prob::CaputoODEProblem, alg::WeakLocal{A,Solver};
    reltol = 1e-8, abstol = 1e-8, kwargs...) where {A,Solver<:DiffEqBase.AbstractODEAlgorithm}
    c, rates = _weak_weights(prob, alg.weak_local_approximation)
    t0 = zero(prob.T)
    prob.T == 0 && return CaputoODESolution([_copy_state(prob.u0)], [t0])
    u0, _ = _initial_state_data(prob, t0)
    if u0 isa Number
        factors0 = [zero(u0) for _ in eachindex(c)]
        reconstruct = v -> u0 + sum(c[n] * v[n] for n in eachindex(c))
        F = function(v, p, t)
            physical = reconstruct(v)
            g = _check_rhs_shape(physical, prob.f(physical, p, t))
            _check_finite_state(g, "weak-local right-hand side at t=$t")
            return [-rates[n] * v[n] + g for n in eachindex(c)]
        end
    else
        factors0 = zeros(eltype(u0), length(u0), length(c))
        reconstruct = v -> u0 + reshape(v * c, size(u0))
        F = function(v, p, t)
            physical = reconstruct(v)
            g = _check_rhs_shape(physical, prob.f(physical, p, t))
            _check_finite_state(g, "weak-local right-hand side at t=$t")
            return -v .* transpose(rates) .+ vec(g)
        end
    end
    local_prob = ODEProblem(F, factors0, (t0, prob.T), prob.p)
    sol = OrdinaryDiffEq.solve(local_prob, alg.ode_solver; reltol, abstol, kwargs...)
    SciMLBase.successful_retcode(sol) ||
        error("the finite-factor ODE solve failed with return code $(sol.retcode)")
    u = [reconstruct(v) for v in sol.u]
    return CaputoODESolution(u, sol.t)
end
