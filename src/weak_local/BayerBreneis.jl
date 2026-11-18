# Bayer–Breneis, Quantitative Finance 23 (2023), 53–70, Sections 2.1/4.2.
# DOI 10.1080/14697688.2022.2139193; preprint arXiv:2108.05048.
# These are Gaussian rules for the strong kernel approximation, not the
# separate weak-approximation construction in their later paper.

using QuadGK

"""
    WeakLocalApproximationBB2023(α, m, n; T=1, rule=:legacy,
                               optimize_zero=(rule === :practical), target_N=m*n)
    WeakLocalApproximationBB2023(α, N; T=1, rule=:practical,
                               optimize_zero=(rule === :practical))

Approximate `t^(α-1)/Γ(α)` for `1/2 < α < 1` by a positive exponential sum.
The three-argument form specifies `m` Gaussian nodes on each of `n`
geometric intervals. Its default preserves the historical unit-horizon
rule, including `m*n+1` in the interval formulas and the unoptimised zero
mode. An explicit `T` rescales the rates and weights to the chosen horizon.

`rule=:practical` uses the empirical interval prescription of Bayer–Breneis,
Section 4.2; it is not a new convergence theorem. Its interval formula uses
the nominal positive-node count `target_N`, which defaults to `m*n` in the
three-argument form.
The two-argument form takes a *target* number `N` of positive nodes, rounds
the recommended Gaussian order and interval count, and retains the requested
`N` in the interval prescription, as in the authors' implementation. The returned number of factors, including
the zero-rate mode, is `length_of_basis(approximation) == m*n+1` and may differ
from `N+1`. Fixing `m` independently does not imply the paper's asymptotic rate.

With `optimize_zero=true`, minimise the full kernel L² error on `[0,T]`
over the zero-mode weight (Remark 2.14). This also matches the kernel's
integral exactly, up to numerical quadrature and rounding. Kernel fitting
and subsequent time discretisation have separate errors.
"""
mutable struct WeakLocalApproximationBB2023 <: WeakLocalApproximation
    α::Float64
    m::Int64
    n::Int64
    target_N::Int64
    T::Float64
    rule::Symbol
    optimize_zero::Bool
    c::Vector{Float64}
    γ::Vector{Float64}
    function WeakLocalApproximationBB2023(α::Real, m::Integer, n::Integer;
        T::Real = 1.0, rule::Symbol = :legacy, optimize_zero::Bool = (rule === :practical),
        target_N::Integer = Base.checked_mul(Int(m), Int(n)))
        order, horizon = Float64(α), Float64(T)
        isfinite(order) && 0.5 < order < 1 || throw(ArgumentError("BB2023 weights require 1/2 < α < 1 in Float64"))
        m > 0 && n > 0 || throw(ArgumentError("m and n must be positive"))
        target_N > 0 || throw(ArgumentError("target_N must be a positive node count"))
        isfinite(horizon) && horizon > 0 || throw(ArgumentError("T must be finite and positive in Float64"))
        rule in (:legacy, :practical) || throw(ArgumentError("rule must be :legacy or :practical"))
        Base.checked_add(Base.checked_mul(Int(m), Int(n)), 1)
        weak_markovian = new(order, m, n, target_N, horizon, rule, optimize_zero, Float64[], Float64[])
        generate_weights!(weak_markovian)
        return weak_markovian
    end
end

function WeakLocalApproximationBB2023(α::Real, N::Integer;
    T::Real = 1.0, rule::Symbol = :practical, optimize_zero::Bool = (rule === :practical))
    order = Float64(α)
    isfinite(order) && 0.5 < order < 1 || throw(ArgumentError("BB2023 weights require 1/2 < α < 1 in Float64"))
    N > 0 || throw(ArgumentError("the target positive-node count N must be positive"))
    rule in (:legacy, :practical) || throw(ArgumentError("rule must be :legacy or :practical"))
    H = order - 0.5
    A = sqrt(1 / H + 1 / (1.5 - H))
    m = rule === :practical ? max(1, round(Int, 0.9 * sqrt(N) / A)) :
        max(1, ceil(Int, 0.4275 * sqrt(N) / A))
    n = max(1, round(Int, N / m))
    return WeakLocalApproximationBB2023(order, m, n; T, rule, optimize_zero, target_N = N)
end

function weights(weak_markovian::WeakLocalApproximationBB2023)
    return weak_markovian.c, weak_markovian.γ
end

using Polynomials

# Construct the quadrature on [-1,1], rather than taking polynomial roots
# on physical intervals spanning many orders of magnitude. The Jacobi
# eigenproblem gives real nodes and nonnegative weights by construction.
function _gaussian_interval(a::Real, b::Real, w, m::Integer)
    m > 0 && isfinite(a) && isfinite(b) && a < b ||
        throw(ArgumentError("require a finite nonempty interval and positive quadrature order"))
    halfwidth = (b - a) / 2
    midpoint = a + halfwidth
    weight = x -> halfwidth * w(midpoint + halfwidth * x)
    dotw = (f, g) -> quadgk(x -> f(x) * g(x) * weight(x), -1.0, 1.0; rtol = 1e-11)[1]
    mass = quadgk(weight, -1.0, 1.0; rtol = 1e-11)[1]
    isfinite(mass) && mass > 0 || error("Gaussian quadrature requires a positive finite mass")
    diagonal, offdiagonal = zeros(m), zeros(m - 1)
    x = Polynomial([0.0, 1.0])
    previous, current = Polynomial([0.0]), Polynomial([inv(sqrt(mass))])
    for j = 1:m
        diagonal[j] = dotw(x * current, current)
        if j < m
            residual = (x - diagonal[j]) * current
            j > 1 && (residual -= offdiagonal[j - 1] * previous)
            norm_squared = dotw(residual, residual)
            isfinite(norm_squared) && norm_squared > 0 || error("Gaussian recurrence lost positive definiteness")
            offdiagonal[j] = sqrt(norm_squared)
            previous, current = current, residual / offdiagonal[j]
        end
    end
    decomposition = eigen(SymTridiagonal(diagonal, offdiagonal))
    nodes = midpoint .+ halfwidth .* decomposition.values
    coefficients = mass .* abs2.(decomposition.vectors[1, :])
    all(z -> a < z < b, nodes) && all(>(0), coefficients) ||
        error("Gaussian quadrature nodes or weights lost positivity")
    return nodes, coefficients
end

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
Legacy helper treating N as an approximate total factor count, including
the zero mode. Retained for compatibility. The two-argument BB constructor
instead takes a target count of positive nodes and selects its own m,n.
"""
function m_and_n_from_N(N::Integer, α::Real)::Tuple{Int,Int}
    N >= 2 || throw(ArgumentError("N must be at least two"))
    0.5 < α < 1 || throw(ArgumentError("require 1/2 < α < 1"))
    H = α - 0.5
    A = sqrt(1 / H + 1 / (1.5 - H))
    beta = 0.4275
    m = max(1, ceil(Int, beta / A * sqrt(N)))
    n = max(1, round(Int, (N - 1) / m))
    return m, n
end

"""
Geometric partition of the Laplace-variable interval, not a time mesh.
The practical prescription is Section 4.2; the legacy prescription is
retained with its historical node-count convention. Both scale as 1/T.
"""
function space_decomposition(weak_markovian::WeakLocalApproximationBB2023)::Vector{Float64}
    n = weak_markovian.n
    m = weak_markovian.m
    H = weak_markovian.α - 0.5
    A = sqrt(1 / H + 1 / (3 / 2 - H))
    ξ = zeros(n + 1)
    if weak_markovian.rule === :legacy
        # Preserve the original three-argument API exactly when T=1.
        N = n * m + 1
        ξ[1] = exp(-1.06418 / ((3 / 2 - H) * A) * sqrt(N)) / weak_markovian.T
        ξ[n+1] = exp(1.06418 / (H * A) * sqrt(N)) / weak_markovian.T
    elseif weak_markovian.rule === :practical
        # The nominal N counts positive nodes before rounding m,n. The
        # additional zero mode gives m*n+1 actual factors. Keep the nominal
        # N in these bounds, as in the authors' Gaussian_parameters code:
        # https://github.com/SimonBreneis/approximations_to_fractional_stochastic_volterra_equations/blob/master/RoughKernel.py
        N = weak_markovian.target_N
        ξ[1] = 0.65 * exp(3.1 * H - 1.8 * sqrt(N) / ((1.5 - H) * A)) / weak_markovian.T
        # The prefactor is exp(3*H^(-0.4)); PDF text extraction can flatten
        # the nested superscript into the incorrect exp(3*H - 0.4).
        ξ[n+1] = exp(3 * H^(-0.4) + 1.8 * sqrt(N) / (H * A)) / weak_markovian.T
    else
        throw(ArgumentError("rule must be :legacy or :practical"))
    end
    for i = 2:n
        ξ[i] = exp(log(ξ[1]) + (log(ξ[n+1]) - log(ξ[1])) * (i - 1) / n)
    end
    all(isfinite, ξ) && all(>(0), ξ) && all(>(0), diff(ξ)) ||
        throw(ArgumentError("the requested Gaussian intervals exceed floating-point range"))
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

    c = Float64[]
    γ = Float64[]
    append!(γ, [0.0])
    append!(c, [cH / (0.5 - H) * ξ[1]^(0.5 - H)])

    for k = 1:n
        nodes, coefficients = _gaussian_interval(ξ[k], ξ[k+1], w, m)
        append!(γ, nodes)
        append!(c, coefficients)
    end

    if weak_markovian.optimize_zero
        T = weak_markovian.T
        exact_mass = T^α / gamma(α + 1)
        positive_mass = sum(c[i] * (γ[i] * T == 0 ? T : -expm1(-γ[i] * T) / γ[i])
            for i in 2:length(c))
        residual_mass = exact_mass - positive_mass
        # Differentiating the squared L² error in c[1] gives c[1]=residual/T.
        # This is nonnegative for exact Gaussian weights: Gaussian quadrature
        # underestimates exp(-t*x), whose even derivatives are positive, on
        # each finite interval; the omitted Laplace intervals also contribute
        # positively. Only a roundoff-sized negative residual is clipped.
        tolerance = 128 * eps(max(exact_mass, positive_mass))
        isfinite(residual_mass) && residual_mass >= -tolerance ||
            error("Gaussian kernel mass exceeds the exact mass; cannot form a nonnegative optimal zero mode")
        c[1] = max(0.0, residual_mass) / T
    end

    weak_markovian.c = c
    weak_markovian.γ = γ
    return nothing
end

function kernel(weak_markovian::WeakLocalApproximationBB2023, t::Real)
    c, γ = weights(weak_markovian)
    return weak_markovian_kernel_from_weights(t, c, γ)
end
