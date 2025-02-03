export RKSchemeLubichExample13
using LinearAlgebra

"""
Solution of
```math
    C^D^\\alpha u = f(u(t),p,t), 
    u(0) = u_0
```
Runge-Kutta methods introduced in
[Lubich, Mathematics of Computation, 2023] 
"""
struct RKExplicitTableau
    α::Float64
    A::LowerTriangular{Float64}
    b::Vector{Float64}
    c::Vector{Float64}
    function RKExplicitTableau(α, A, b, c)
        if size(A, 1) != length(c)
            error("length(c) must be the number of rows in A")
            if size(A, 2) != length(b)
                error("length(b) must be the number of rows in A")
            end
            if norm(diag(A)) > 1e-10
                error("For an explicit method the diagonal of A must be null")
            end
            if abs(c[1]) > 1e-10
                error("In an explicit method we expect c[1] = 0")
            end
            return new(α, A, b, c)
        end
        return new(α, A, b, c)
    end
end

struct RungeKuttaExplicitCaputoODEAlgorithm{tType} <:
       CaputoOrdinaryDiffEqAlgorithm where {tType}
    dt::tType
    tableau::RKExplicitTableau
    """
        integral(α, T, t::Vector{Float64}, f::Vector{Float64})
    must approximate 1/Γ(α) \\int_0^{t_max} (T-s)^{\alpha - 1} F(s) ds 
    given t = [t_i], and f = [f(t_i))] 
    We assume `length(t) == length(f)`
    """
    integral::Function
end

function solve(
    prob::CaputoODEProblem{uType,tType},
    alg::RungeKuttaExplicitCaputoODEAlgorithm{tType},
)::CaputoODESolution{Vector{uType},Vector{tType}} where {uType,tType<:Number}
    f = prob.f
    T = prob.T
    u0 = prob.u0
    p = prob.p
    dt = alg.dt
    α = prob.α

    a = alg.tableau.A
    b = alg.tableau.b
    c = alg.tableau.c
    if norm(prob.α - alg.tableau.α) > 1e-5
        error("The α of problem and tableau does not match")
    end
    m = size(a, 1)

    t = [k * dt for k = 0:ceil(Int64, T / dt)]

    u = Vector{uType}(undef, length(t))
    u[1] = u0

    for k = 1:(length(t)-1)
        K = zeros(m)
        for i = 1:m
            K[i] = f(u[k] + a[i, :]' * K, p, t[k] + c[i] * dt)
        end
        F = u0 + alg.integral(α, t[k+1], view(t, 1:k), f.(view(u, 1:k), p, view(t, 1:k)))
        u[k+1] = F + dt * (b' * K)
    end
    return CaputoODESolution(u, t)
end

function LubichExample13Tableau()::RKExplicitTableau
    α = 0.5
    c = [0, 2 / 3, 1]
    A = LowerTriangular([0 0 0; 2*sqrt(6)/3 0 0; 0 2 0])
    b = [2 / 3, 0, 4 / 3]
    return RKExplicitTableau(α, A, b, c)
end

function RKSchemeLubichExample13(dt::Float64)::RungeKuttaExplicitCaputoODEAlgorithm
    @warn "The convergence of Runge-Kutta seems still very slow"

    α = 0.5
    tableau = LubichExample13Tableau()
    integral = (α, T, t, f) -> RLIntegral_generalized_piecewise_constant(α, T, t, f)
    # integral = (α, T, t, f) -> RLIntegral_piecewise_linear_uniform_mesh(α, T, dt, f)
    return RungeKuttaExplicitCaputoODEAlgorithm{Float64}(dt, tableau, integral)
end
