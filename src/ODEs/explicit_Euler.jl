export ExplicitEuler

using SpecialFunctions

"""
Solution of
```math
    C^D^\\alpha u = f(u(t),p,t), 
    u(0) = u_0
```
using explicit Adams
"""
struct ExplicitEuler{tType} <: CaputoOrdinaryDiffEqAlgorithm where {tType}
    dt::tType
end

function solve(
    prob::CaputoODEProblem{uType,tType},
    alg::ExplicitEuler{tType},
)::CaputoODESolution{Vector{uType},Vector{tType}} where {uType,tType<:Number}
    f = prob.f
    α = prob.α
    T = prob.T
    u0 = prob.u0
    p = prob.p
    dt = alg.dt

    t = [k * dt for k = 0:ceil(Int64, T / dt)]

    C2 = dt^α / gamma(α + 1.0)

    u = Vector{uType}(undef, length(t))
    fs = Vector{uType}(undef, length(t))
    u[1] = u0
    fs[1] = f(u0, p, 0.0)

    for k = 1:(length(t)-1)
        j = 1
        b = C2 * ((k - j + 1.0)^α - (k - j)^α)
        u[k+1] = b * fs[1]
        for j = 2:k
            b = C2 * ((k - j + 1.0)^α - (k - j)^α)
            u[k+1] = u[k+1] + b * fs[j]
        end
        fs[k+1] = f(u[k+1], p, t[k+1])
    end
    return CaputoODESolution(u, t)
end