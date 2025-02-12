export ExplicitEulerAdaptativeExtrapolation

using SpecialFunctions

"""
Solution of
```math
    C^D^\\alpha u = f(u(t),p,t), 
    u(0) = u_0
```
using explicit Adams
"""
struct ExplicitEulerAdaptativeExtrapolation{tType} <:
       CaputoOrdinaryDiffEqAdaptativeAlgorithm where {tType}
    α::Float64
    abs_tol::Float64
    rel_tol::Float64
    dt_initial::tType
    N_MAX::Any
    FAC::Any
    FAC_MAX::Any
    FAC_MIN::Any
    function ExplicitEulerAdaptativeExtrapolation(;
        α::Float64,
        abs_tol::Float64 = 1e-5,
        rel_tol::Float64 = 1e-5,
        dt_initial = 1e-3,
        N_MAX = 1e5,
        FAC = 0.8,
        FAC_MAX = 2,
        FAC_MIN = 0.5,
    )
        new{typeof(dt_initial)}(
            α,
            abs_tol,
            rel_tol,
            dt_initial,
            N_MAX,
            FAC,
            FAC_MAX,
            FAC_MIN,
        )
    end
end

function step(
    alg::ExplicitEulerAdaptativeExtrapolation{tType},
    u0::uType,
    t::Vector{tType},
    g::Vector{uType},
    h::tType,
)::Tuple{uType,tType} where {uType,tType<:Number}
    α = alg.α

    n = length(t) - 1 # t[k+1] = t_{k}
    t_new = t[end] + h # t_{n+1} 

    term2 = (t_new - t[end])^α / gamma(α + 1) * g[end]
    if n == 0
        u_new = u0 + term2
    else
        summands = (((t_new - t[k+1])^α - (t_new - t[k+2])^α) * g[k+1] for k = 0:n-1)
        term1 = sum(summands) / gamma(α + 1)
        u_new = u0 + term1 + term2
    end
    return u_new, t_new
end


function solve(
    prob::CaputoODEProblem{uType,tType},
    alg::ExplicitEulerAdaptativeExtrapolation{tType},
)::CaputoODESolution{Vector{uType},Vector{tType}} where {uType,tType<:Number}
    f = prob.f
    T = prob.T
    u0 = prob.u0
    p = prob.p
    h = alg.dt_initial

    if abs(prob.α - alg.α) > 1e-3
        error("α for problem and scheme do not match")
    end

    # Adaptative scheme, so we cannot pre-allocate
    t::Vector{tType} = [0.0]
    u::Vector{uType} = [u0]
    g::Vector{uType} = [f(u0, p, 0.0)]

    while (t[end] < T) && (length(t) < alg.N_MAX)
        accept_step = false
        while !accept_step
            u1, t1 = step(alg, u0, t, g, h)
            g1 = f(u1, p, t1)
            t_extended::Vector{tType} = [t; t1]
            g_extended::Vector{uType} = [g; g1]
            u2, _ = step(alg, u0, t_extended, g_extended, h)
            w, _ = step(alg, u0, t, g, 2 * h)

            sc = alg.abs_tol + alg.rel_tol * maximum([abs.(u[end]), abs.(u2)])
            err = sqrt(sum((u2 - w) .^ 2) / length(u2)) / sc

            order = 1

            h = h * min(alg.FAC_MAX, max(alg.FAC_MIN, alg.FAC * (1 / err)^(order + 1)))

            if err <= 1
                accept_step = true
                append!(t, [t1])
                append!(u, [u1])
                append!(g, [g1])
            else
                # We go through the loop again
            end

        end
    end
    return CaputoODESolution(u, t)
end
