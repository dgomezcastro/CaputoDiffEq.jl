# Bayer-Breneis Gaussian quadrature approximation

using QuadGK

mutable struct WeakLocalApproximationBB2023 <: WeakLocalApproximation
    α::Float64
    m::Int64
    n::Int64
    c::Vector{Float64}
    γ::Vector{Float64}
    function WeakLocalApproximationBB2023(α, m, n)
        if !(0.5 < α ≤ 1)
            throw(ValueError("Invalid α=$α"))
        end
        weak_markovian = new(α, m, n, [], [])
        generate_weights!(weak_markovian)
        return weak_markovian
    end
end

function weights(weak_markovian::WeakLocalApproximationBB2023)
    return weak_markovian.c, weak_markovian.γ
end

using Polynomials

function Gaussian_basis(
    a::Float64,
    b::Float64,
    w::Function,
    m::Int64,
)::Tuple{Vector{Polynomial},Vector{Float64}}
    dotw(f, g) = quadgk(x -> f(x) * g(x) * w(x), a, b, rtol = 1e-8)[1]

    ps = zeros(Polynomial, m + 1)
    norms = zeros(m + 1)

    ps[1] = Polynomial([1.0])
    norms[1] = dotw(ps[1], ps[1])

    x = Polynomial([0.0, 1.0])

    for r = 1:m
        q = (x - dotw(x * ps[r], ps[r]) / norms[r]) * ps[r]
        for j = 1:r-1
            q = q - dotw(x * ps[r], ps[j]) / norms[j] * ps[j]
        end
        ps[r+1] = q
        norms[r+1] = dotw(q, q)
    end

    return (ps, norms)
end

"""
For large N we can recover m, n so that the scaling is nice
"""
function m_and_n_from_N(N)::Tuple{Int64,Int64}
    beta = 0.4275 #magical number from the paper
    m = round(Int64, beta / A * sqrt(N))
    n = round(Int64, A / beta * sqrt(N))
    return m, n
end

"""
In Bayer-Breneis 2023 the authors decompose (0,∞) (instead of (0,T)) using the following spatial decomposition.

In Remark 2.6 they specify that this could be not optimal. In fact it does not depend on T.
"""
function space_decomposition(weak_markovian::WeakLocalApproximationBB2023)::Vector{Float64}
    # magical numbers from the paper
    alpha = 1.06418
    a = 1
    b = 1

    n = weak_markovian.n
    m = weak_markovian.m
    H = weak_markovian.α - 0.5
    A = sqrt(1 / H + 1 / (3 / 2 - H))
    ξ = zeros(n + 1)
    N = n * m + 1
    ξ[1] = a * exp(-alpha / ((3 / 2 - H) * A) * sqrt(N))
    ξ[n+1] = b * exp(alpha / (H * A) * sqrt(N))
    for i = 2:n
        ξ[i] = ξ[1] * (ξ[n+1] / ξ[1])^((i - 1) / n)
    end
    return ξ
end

function generate_weights!(weak_markovian::WeakLocalApproximationBB2023)::Nothing
    α = weak_markovian.α
    n = weak_markovian.n
    m = weak_markovian.m
    H = α - 0.5

    ξ = space_decomposition(weak_markovian)

    cH = 1 / (gamma(0.5 - H) * gamma(H + 0.5))
    w(x) = cH * x^(-α)

    c = []
    γ = []
    append!(γ, [0.0])
    append!(c, [cH / (0.5 - H) * ξ[1]^(0.5 - H)])

    for k = 1:n
        ps, norms = Gaussian_basis(ξ[k], ξ[k+1], w, m)
        x = roots(ps[end])
        append!(γ, x)
        pm_diff = derivative(ps[m+1])
        append!(c, [norms[m] / (pm_diff(x[i]) * ps[m](x[i])) for i in eachindex(x)])
    end

    weak_markovian.c = c
    weak_markovian.γ = γ
    return nothing
end

function kernel(weak_markovian::WeakLocalApproximationBB2023, t::Float64)::Float64
    c, γ = weights(weak_markovian)
    return weak_markovian_kernel_from_weights(t, c, γ)
end