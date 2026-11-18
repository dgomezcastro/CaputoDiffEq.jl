# Geometrically spaced Laplace-measure quadrature, Abi Jaber (2019).
using QuadGK, Optim

"""
    WeakLocalApproximationJaber2019(α, N, T[, r_N])

Positive exponential approximation for `0 < α < 1`. With no `r_N`, choose
`r_N` in `[1.01,10]` by minimising the *truncated* squared kernel error on
`[WEAK_MARKOVIAN_INTEGRATION_ϵ,T]`, as in the original experiments. This is
not a full L² error; the latter is infinite for fractional kernels with
`α ≤ 1/2`. Supplying `r_N > 1` avoids the fit.
"""
mutable struct WeakLocalApproximationJaber2019 <: WeakLocalApproximation
    α::Float64
    N::Int
    T::Float64
    r_N::Float64
    function WeakLocalApproximationJaber2019(α::Real, N::Integer, T::Real, r_N::Real)
        isfinite(α) && 0 < α < 1 || throw(ArgumentError("Jaber weights require 0 < α < 1"))
        N > 0 || throw(ArgumentError("N must be positive"))
        isfinite(T) && T > 0 || throw(ArgumentError("T must be finite and positive"))
        isfinite(r_N) && r_N > 1 || throw(ArgumentError("r_N must be finite and greater than one"))
        return new(α, N, T, r_N)
    end
end

function WeakLocalApproximationJaber2019(α::Real, N::Integer, T::Real)
    approximation = WeakLocalApproximationJaber2019(α, N, T, 2.0)
    generate_weights!(approximation)
    return approximation
end

"""
    L2_distance_squared(K, K_N, T; lower_limit=WEAK_MARKOVIAN_INTEGRATION_ϵ)

Integrate `abs2(K(t)-K_N(t))` on `[lower_limit,T]`. The historical default
excludes the singular origin and measures a truncated error. Set
`lower_limit=0` only when the full squared difference is integrable.
Quadrature failures are reported rather than silently replaced by infinity.
"""
function L2_distance_squared(K, K_N, T::Real;
    lower_limit::Real = WEAK_MARKOVIAN_INTEGRATION_ϵ)
    isfinite(T) && isfinite(lower_limit) && 0 <= lower_limit <= T ||
        throw(ArgumentError("require 0 ≤ lower_limit ≤ T with finite endpoints"))
    lower_limit == T && return zero(float(T))
    return quadgk(t -> abs2(K(t) - K_N(t)), lower_limit, T; rtol = 1e-7)[1]
end

function weights(approximation::WeakLocalApproximationJaber2019, r_N::Real)
    isfinite(r_N) && r_N > 1 || throw(ArgumentError("r_N must be finite and greater than one"))
    α, N = approximation.α, approximation.N
    logr = log(r_N)
    mass_scale = expm1((1 - α) * logr) / (gamma(α) * gamma(2 - α))
    rate_scale = (1 - α) * expm1((2 - α) * logr) /
        ((2 - α) * expm1((1 - α) * logr))
    c = [mass_scale * exp((1 - α) * (i - 1 - N / 2) * logr) for i = 1:N]
    rates = [rate_scale * exp((i - 1 - N / 2) * logr) for i = 1:N]
    all(isfinite, c) && all(isfinite, rates) ||
        throw(ArgumentError("the requested geometric weights overflow; reduce N or r_N"))
    return c, rates
end

weights(approximation::WeakLocalApproximationJaber2019) = weights(approximation, approximation.r_N)

function kernel(approximation::WeakLocalApproximationJaber2019, t::Real)
    c, rates = weights(approximation)
    return weak_markovian_kernel_from_weights(t, c, rates)
end

function kernel(approximation::WeakLocalApproximationJaber2019, r_N::Real, t::Real)
    c, rates = weights(approximation, r_N)
    return weak_markovian_kernel_from_weights(t, c, rates)
end

function generate_weights!(approximation::WeakLocalApproximationJaber2019)
    α, T = approximation.α, approximation.T
    T > WEAK_MARKOVIAN_INTEGRATION_ϵ ||
        throw(ArgumentError("automatic fitting requires T > WEAK_MARKOVIAN_INTEGRATION_ϵ; supply r_N explicitly"))
    K = t -> fractional_kernel(t, α)
    function objective(r)
        c, rates = weights(approximation, r)
        K_N = t -> weak_markovian_kernel_from_weights(t, c, rates)
        return L2_distance_squared(K, K_N, T; lower_limit = WEAK_MARKOVIAN_INTEGRATION_ϵ)
    end
    result = optimize(objective, 1.01, 10.0, Optim.Brent())
    Optim.converged(result) || error("the geometric kernel fit did not converge")
    approximation.r_N = Optim.minimizer(result)
    return nothing
end
