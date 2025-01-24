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
    g = Vector{uType}(undef, length(t)) # g[i] = f(u[i],p,t[i])
    u[1] = u0
    g[1] = f(u0, p, 0.0)

    k = 1 # Done separately to avoid empty iterators
    u[k+1] = C2 * (k^α - (k - 1)^α) * g[1]
    g[k+1] = f(u[k+1], p, t[k+1])

    for k = 2:(length(t)-1)
        b = C2 * (k^α - (k - 1)^α) # j = 1
        summands = (((k - j + 1.0)^α - (k - j)^α) * g[j] for j = 2:k)
        u[k+1] = b * g[1] + C2 * sum(summands)
        g[k+1] = f(u[k+1], p, t[k+1])
    end
    return CaputoODESolution(u, t)
end
