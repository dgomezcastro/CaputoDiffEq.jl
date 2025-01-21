using SpecialFunctions, QuadGK, Optim

export WeakLocalApproximation, WeakLocal

abstract type WeakLocalApproximation end

"""
Solution of
```math
    C^D^\\alpha u = f(u(t),p,t), 
    u(0) = u_0
```
using explicit weak local approximation and a solver from OrdinaryDiffEq.jl
"""

using DiffEqBase, OrdinaryDiffEq

struct WeakLocal <: CaputoDiffEqAlgorithm
    weak_local_approximation::WeakLocalApproximation
    ode_solver::DiffEqBase.AbstractODEAlgorithm
    function WeakLocal(weak_local_approximation::WeakLocalApproximation, ode_solver::DiffEqBase.AbstractODEAlgorithm)
        return new(weak_local_approximation, ode_solver)
    end
end

"""
    fractional_kernel(t,α)

Returns \$t^{α-1} / Γ(α)\$
"""
function fractional_kernel(t, α)::Float64
    return t^(α - 1) / gamma(α)
end

"""
    weak_markovian_kernel_from_weights(t::Float64, c::Vector, γ::Vector)::Float64
Computes \$\\sum_{i=1}^N c_i e^{-γ_i t}\$.
"""
function weak_markovian_kernel_from_weights(t::Float64, c::Vector, γ::Vector)::Float64
    return sum(c[n] * exp(-γ[n] * t) for n in eachindex(c))
end
function length_of_basis(weak_markovian::WeakLocalApproximation)::Int64
    c, _ = weights(weak_markovian)
    return length(c)
end

WEAK_MARKOVIAN_INTEGRATION_ϵ = 1e-5
export WEAK_MARKOVIAN_INTEGRATION_ϵ

export fractional_kernel, kernel, weights, L2_distance_squared
export WeakLocalApproximationJaber2019, WeakLocalApproximationBB2023

export length_of_basis

include("Jaber.jl")
include("BayerBreneis.jl")


function solve(prob::CaputoDEProblem{uType,tType}, alg::WeakLocal)::CaputoDESolution{Vector{uType},Vector{tType}} where {uType,tType}
    if abs(prob.α - alg.weak_local_approximation.α) > 1e-2
        throw(ValueError("α in Problem and Solver do not match"))
    end
    if uType <: Array
        @warn "Weak local solvers cannot be used for systems. Arrays with non-number element types, such as `Array{Array{Float64}}`, are not supported by the OrdinaryDiffEq.jl. This could be fixed by using, for example, RecursiveArrays"
    end

    f = prob.f
    tspan = (0.0, prob.T)
    u0 = prob.u0

    c, γ = weights(alg.weak_local_approximation)

    u_from_v = v -> sum(c .* v) # u = \sum_i c_i v[i]

    # Pick v0 such that sum(c .* v0) = u0
    v0 = [0.0 * u0 for i in eachindex(c)]
    v0[1] = prob.u0 / c[1]

    F = (v, p, t) -> [-γ[i] * (v[i] - v0[i]) + f(u_from_v(v), p, t) for i in eachindex(c)]

    local_prob = ODEProblem(F, v0, tspan)

    sol = OrdinaryDiffEq.solve(local_prob, alg.ode_solver, reltol=1e-8, abstol=1e-8)

    u = [u_from_v(v) for v in sol.u]

    return CaputoDESolution(u, sol.t)
end