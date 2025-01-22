"""
Solution of
```math
    C^D^\\alpha u = f(u(t),p,t), 
    u(0) = u_0
```
using explicit weak local approximation and a solver from OrdinaryDiffEq.jl
"""

abstract type WeakLocalODEAlgorithm end

using DiffEqBase, OrdinaryDiffEq

struct WeakLocal{Solver} <:
       CaputoOrdinaryDiffEqAlgorithm where {Solver<:WeakLocalODEAlgorithm}
    weak_local_approximation::WeakLocalApproximation
    ode_solver::Solver
    function WeakLocal(
        weak_local_approximation::WeakLocalApproximation,
        ode_solver::Solver,
    ) where {Solver}
        return new{Solver}(weak_local_approximation, ode_solver)
    end
end

"""
Implicit-Explicit Euler scheme
"""
struct IMEXEuler <: WeakLocalODEAlgorithm
    dt::Float64
end
export IMEXEuler

function solve(
    prob::CaputoODEProblem{uType,tType},
    alg::WeakLocal{IMEXEuler},
)::CaputoODESolution{Vector{uType},Vector{tType}} where {uType,tType}
    if abs(prob.α - alg.weak_local_approximation.α) > 1e-2
        throw(ValueError("α in Problem and Solver do not match"))
    end
    if uType <: Array
        @warn "Weak local solvers cannot be used for systems."
    end

    f = prob.f
    u0 = prob.u0
    p = prob.p
    c, γ = weights(alg.weak_local_approximation)
    n_eqs = length(c)

    dt = alg.ode_solver.dt
    t = [k * dt for k = 0:ceil(Int64, prob.T / dt)]

    u = Array{uType}(undef, length(t))
    u[1] = u0

    # Pick v0 such that sum(c .* v0) = u0
    v0 = [0.0 * u0 for i in eachindex(c)]
    v0[1] = u0 / c[1]
    v = copy(v0)

    a = 1 ./ (ones(length(v)) + γ * dt)
    for j = 2:length(t)
        rhs = v + dt * (γ .* v0 .+ f(u[j-1], p, t))
        v = a .* rhs
        u[j] = sum(c .* v)
    end

    return CaputoODESolution(u, t)
end

"""
Use OrdinaryDiffEq.jl to solve the system. This is less efficient but could be more stable.
"""
function solve(
    prob::CaputoODEProblem{uType,tType},
    alg::WeakLocal{Solver},
)::CaputoODESolution{
    Vector{uType},
    Vector{tType},
} where {uType,tType,Solver<:DiffEqBase.AbstractODEAlgorithm}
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

    sol = OrdinaryDiffEq.solve(local_prob, alg.ode_solver, reltol = 1e-8, abstol = 1e-8)

    u = [u_from_v(v) for v in sol.u]

    return CaputoODESolution(u, sol.t)
end