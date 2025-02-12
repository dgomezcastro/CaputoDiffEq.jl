export ExplicitEulerAdaptative

using SpecialFunctions

"""
Solution of
```math
    C^D^\\alpha u = f(u(t),p,t), 
    u(0) = u_0
```
using explicit Adams
"""
struct ExplicitEulerAdaptative{tType} <:
       CaputoOrdinaryDiffEqAdaptativeAlgorithm where {tType}
    α::Float64
    ε::tType
    n_max::Int64
    function ExplicitEulerAdaptative(; α::Float64, ε = 1e-5, n_max::Int64 = 10_000)
        new{typeof(ε)}(α, ε, n_max)
    end
end

function step(
    alg::ExplicitEulerAdaptative{tType},
    u0::uType,
    t::Vector{tType},
    t_new::tType,
    g::Vector{uType},
)::uType where {uType,tType<:Number}
    α = alg.α
    n = length(t) - 1

    term2 = (t_new - t[end])^α / gamma(α + 1) * g[end]
    if n == 0
        u_new = u0 + term2
    else
        summands = (((t_new - t[k+1])^α - (t_new - t[k+2])^α) * g[k+1] for k = 0:n-1)
        term1 = sum(summands) / gamma(α + 1)
        u_new = u0 + term1 + term2
    end
    return u_new
end


function solve(
    prob::CaputoODEProblem{uType,tType},
    alg::ExplicitEulerAdaptative{tType},
)::CaputoODESolution{Vector{uType},Vector{tType}} where {uType,tType<:Number}
    f = prob.f
    T = prob.T
    u0 = prob.u0
    p = prob.p
    ε = alg.ε

    if abs(prob.α - alg.α) > 1e-3
        error("α for problem and scheme do not match")
    end
    α = prob.α

    # Adaptative scheme, so we cannot pre-allocate
    t::Vector{tType} = [0.0]
    u::Vector{uType} = [u0]
    g::Vector{uType} = [f(u0, p, 0.0)]

    gammaalphaplus = gamma(α + 1)
    h = 1e-10
    ηα = (f(u[1] + h * g[1], p, t[1]) - f(u[1], p, t[1])) / h # ≈ \frac{\partial f}{\partial u} (u[1],t[1]) f(u[1],t[1])
    t_new = min(T, (ε * gammaalphaplus / norm(ηα))^(1 / α))
    u_new = step(alg, u0, t, t_new, g)
    g_new = f(u_new, p, t_new)
    append!(t, [t_new])
    append!(u, [u_new])
    append!(g, [g_new])

    while (t[end] < T) && (length(t) < alg.n_max)
        η1 = (g[end] - g[end-1]) / (t[end] - t[end-1])
        t_new = min(T, t[end] + ε * gammaalphaplus / norm(η1))
        u_new = step(alg, u0, t, t_new, g)
        g_new = f(u_new, p, t_new)

        append!(t, [t_new])
        append!(u, [u_new])
        append!(g, [g_new])

    end
    return CaputoODESolution(u, t)
end
