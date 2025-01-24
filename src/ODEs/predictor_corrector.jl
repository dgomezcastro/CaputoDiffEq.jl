export PredictorCorrector

using SpecialFunctions

"""
Solution of
```math
    C^D^\\alpha u = f(u(t),p,t), 
    u(0) = u_0
```
using predictor-corrector Adams method from 
[K. Diethelm, N. J. Ford, and A. D. Freed, 2002] 
"""
struct PredictorCorrector{tType} <: CaputoOrdinaryDiffEqAlgorithm where {tType}
    dt::tType
end

function solve(
    prob::CaputoODEProblem{uType,tType},
    alg::PredictorCorrector{tType},
)::CaputoODESolution{Vector{uType},Vector{tType}} where {uType,tType<:Number}
    f = prob.f
    α = prob.α
    T = prob.T
    u0 = prob.u0
    p = prob.p
    dt = alg.dt

    t = [k * dt for k = 0:ceil(Int64, T / dt)]

    C1 = dt^α / gamma(α + 2.0)
    C2 = dt^α / gamma(α + 1.0)

    u = Vector{uType}(undef, length(t))
    g = Vector{uType}(undef, length(t)) # g[j] = f(u[j],p,t[j])
    u[1] = u0
    g[1] = f(u[1], p, t[1])

    for k = 1:(length(t)-1)
        j = 1
        b = C2 * ((k - j + 1.0)^α - (k - j)^α) # (t_k^{α} - t_{k-1}^{α})/...
        u_P::uType = b * g[1] # Predictor step

        a = C1 * ((k - 1)^(α + 1.0) - (k - 1 - α) * k^α)
        u[k+1] = a * g[1]
        # Using generators here would be worse for performance (I tried)
        # It makes sense since generators would use two for loops in j, whereas in this way we a single for loop 
        for j = 2:k
            b = C2 * ((k - j + 1.0)^α - (k - j)^α)
            u_P = u_P + b * g[j]
            a = C1 * ((k + 2 - j)^(α + 1) + (k - j)^(α + 1) - 2 * (k - j + 1)^(α + 1))
            u[k+1] = u[k+1] + a * g[j]
        end
        u[k+1] = u[k+1] + C1 * f(u_P, p, t[k+1])
        g[k+1] = f(u[k+1], p, t[k+1])
    end
    return CaputoODESolution(u, t)
end