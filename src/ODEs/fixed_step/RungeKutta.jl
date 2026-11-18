export RKSchemeLubichExample13
using LinearAlgebra

"""
    RKExplicitTableau(α, A, b, c)

Explicit Volterra tableau for the *normalised* Caputo kernel
`t^(α-1)/Γ(α)`. Stage and output coefficients include `1/Γ(α)`;
all local contributions are multiplied by the actual step length to
power `α`. A tableau alone does not prescribe the history quadrature
or guarantee a global convergence order.
"""
struct RKExplicitTableau
    α::Float64
    A::Matrix{Float64}
    b::Vector{Float64}
    c::Vector{Float64}
    function RKExplicitTableau(α::Real, A::AbstractMatrix, b::AbstractVector, c::AbstractVector)
        isfinite(α) && 0 < α <= 1 || throw(ArgumentError("require 0 < α ≤ 1"))
        m = length(c)
        m > 0 && size(A) == (m, m) && length(b) == m ||
            throw(DimensionMismatch("A must be square with length(b) == length(c) stages"))
        all(isfinite, A) && all(isfinite, b) && all(isfinite, c) ||
            throw(ArgumentError("tableau coefficients must be finite"))
        all(iszero, triu(A)) || throw(ArgumentError("an explicit tableau must be strictly lower triangular"))
        c[1] == 0 && all(x -> 0 <= x <= 1, c) ||
            throw(ArgumentError("require c[1] = 0 and all stage nodes in [0,1]"))
        return new(α, Matrix{Float64}(A), Vector{Float64}(b), Vector{Float64}(c))
    end
end

struct RungeKuttaExplicitCaputoODEAlgorithm{T<:Real,History} <: CaputoOrdinaryDiffEqAlgorithm
    dt::T
    tableau::RKExplicitTableau
    # integral(α, target_time, history_times, history_rhs) integrates only
    # over [history_times[1], history_times[end]], not up to target_time.
    integral::History
    function RungeKuttaExplicitCaputoODEAlgorithm(dt::Real, tableau::RKExplicitTableau, integral)
        _validate_step(dt)
        return new{typeof(float(dt)),typeof(integral)}(float(dt), tableau, integral)
    end
end

function solve(prob::CaputoODEProblem, alg::RungeKuttaExplicitCaputoODEAlgorithm)
    α = prob.α
    isapprox(α, alg.tableau.α) || throw(ArgumentError("the orders of problem and tableau must match"))
    t = _time_grid(prob.T, alg.dt)
    length(t) == 1 && return CaputoODESolution([_copy_state(prob.u0)], t)
    u0, g0 = _initial_state_data(prob, t[1])
    u = Vector{typeof(u0)}(undef, length(t))
    g = Vector{typeof(g0)}(undef, length(t))
    u[1], g[1] = _copy_state(u0), g0
    A, b, c = alg.tableau.A, alg.tableau.b, alg.tableau.c
    K = Vector{typeof(g0)}(undef, length(c))
    for k = 1:(length(t) - 1)
        h = t[k + 1] - t[k]
        hα = h^α
        history_times, history_rhs = view(t, 1:k), view(g, 1:k)
        for i in eachindex(c)
            stage_time = t[k] + c[i] * h
            Y = u0 + alg.integral(α, stage_time, history_times, history_rhs)
            for j = 1:(i - 1)
                Y += hα * A[i, j] * K[j]
            end
            K[i] = _rhs(prob, Y, stage_time)
        end
        value = u0 + alg.integral(α, t[k + 1], history_times, history_rhs)
        for i in eachindex(b)
            value += hα * b[i] * K[i]
        end
        u[k + 1] = _check_finite_state(value, "Volterra RK solution at t=$(t[k + 1])")
        g[k + 1] = _rhs(prob, u[k + 1], t[k + 1])
    end
    return CaputoODESolution(u, t)
end

function LubichExample13Tableau()
    α = 0.5
    c = [0.0, 2 / 3, 1.0]
    # The legacy coefficients sum to 1/α (and c_i^α/α in each row).
    # Divide by Γ(α) to use the normalised fractional integral. This also
    # gives the exact constant and affine forcing moments at the endpoint.
    A = [0.0 0.0 0.0; 2 * sqrt(6) / 3 0.0 0.0; 0.0 2.0 0.0] / gamma(α)
    b = [2 / 3, 0.0, 4 / 3] / gamma(α)
    return RKExplicitTableau(α, A, b, c)
end

"""
    RKSchemeLubichExample13(dt)

Experimental three-stage Volterra RK scheme at `α = 1/2`, retaining the
historical API name referring to Lubich, *Mathematics of Computation* 41
(1983), 87–102, DOI 10.1090/S0025-5718-1983-0701626-6. The local tableau
is combined here with piecewise-linear product integration of the entire
past. No high-order global convergence claim is made for this combination,
particularly for solutions with a fractional startup singularity.
"""
function RKSchemeLubichExample13(dt::Real)
    return RungeKuttaExplicitCaputoODEAlgorithm(dt, LubichExample13Tableau(),
        RLIntegral_generalized_piecewise_linear)
end
