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

Returns (t, U) where U[j] ≈ u(t_j)
"""
struct PredictorCorrector{tType} <: CaputoDiffEqAlgorithm where {tType}
    dt::tType
end

function solve(prob::CaputoDEProblem{uType,tType}, alg::PredictorCorrector{tType})::CaputoDESolution{Vector{uType},Vector{tType}} where {uType,tType<:Number}
    f = prob.f
    α = prob.α
    T = prob.T
    u0 = prob.u0
    p = prob.p
    dt = alg.dt

    t = collect(0.0:dt:T)

    C1 = dt^α / gamma(α + 2.0)
    C2 = dt^α / gamma(α + 1.0)

    f_at_t0::uType = f(u0, p, 0.0)

    u = Vector{uType}(undef, length(t))
    u[1] = u0

    for k in 1:(length(t)-1)
        j = 1
        b = C2 * ((k - j + 1.0)^α - (k - j)^α) # (t_k^{α} - t_{k-1}^{α})/...
        u_P::uType = b * f_at_t0 # Predictor step

        a = C1 * (k^(α + 1.0) - (k - α) * (k + 1)^α)
        u[k+1] = a * f_at_t0
        for j in 2:k
            f_at_tj = f(u[j], p, t[j])

            b = C2 * ((k - j + 1.0)^α - (k - j)^α)
            u_P = u_P + b * f_at_tj

            a = C1 * ((k + 2 - j)^(α + 1) + (k - j)^(α + 1) - 2 * (k - j + 1)^(α + 1))
            u[k+1] = u[k+1] + a * f_at_tj
        end
        u[k+1] = u[k+1] + C1 * f(u_P, p, t[k+1])
    end
    return CaputoDESolution(u, t)
end