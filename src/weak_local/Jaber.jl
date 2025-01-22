## JABER 2019

using QuadGK, Optim

mutable struct WeakLocalApproximationJaber2019 <: WeakLocalApproximation
    α::Float64
    N::Int64
    T::Float64
    r_N::Float64
    function WeakLocalApproximationJaber2019(α, N, T, r_N)
        return new(α, N, T, r_N)
    end

    function WeakLocalApproximationJaber2019(α, N, T)
        approximation = new(α, N, T, NaN)
        generate_weights!(approximation)
        return approximation
    end
end


function L2_distance_squared(K::Function, K_N::Function, T::Float64)::Float64
    integrand(t) = (K(t) - K_N(t))^2
    local error = Inf
    try
        error, _ = quadgk(integrand, WEAK_MARKOVIAN_INTEGRATION_ϵ, T, rtol = 1e-6)
    catch e
    end
    return error
end

function weights(
    weak_markovian::WeakLocalApproximationJaber2019,
    r_N::Float64,
)::Tuple{Vector,Vector}
    α = weak_markovian.α
    N = weak_markovian.N
    c = [
        (r_N^(1 - α) - 1) * r_N^((α - 1) * (1 + N / 2)) * r_N^((1 - α) * i) /
        (gamma(α) * gamma(2 - α)) for i = 1:N
    ]
    γ = [
        (1 - α) * (r_N^(2 - α) - 1) / ((2 - α) * (r_N^(1 - α) - 1)) * r_N^(i - 1 - N / 2) for i = 1:N
    ]
    return c, γ
end

function weights(weak_markovian::WeakLocalApproximationJaber2019)::Tuple{Vector,Vector}
    return weights(weak_markovian, weak_markovian.r_N)
end

function kernel(weak_markovian::WeakLocalApproximationJaber2019, t::Float64)::Float64
    c, γ = weights(weak_markovian)
    return weak_markovian_kernel_from_weights(t, c, γ)
end

function kernel(
    weak_markovian::WeakLocalApproximationJaber2019,
    r_N::Float64,
    t::Float64,
)::Float64
    c, γ = weights(weak_markovian, r_N)
    return weak_markovian_kernel_from_weights(t, c, γ)
end

function generate_weights!(weak_markovian::WeakLocalApproximationJaber2019)::Nothing
    α = weak_markovian.α
    T = weak_markovian.T
    K = t -> fractional_kernel(t, α)
    K_N(r, t) = kernel(weak_markovian, r, t)
    L2_distance_squared_between_kernels(r) = L2_distance_squared(K, t -> K_N(r, t), T)
    result =
        optimize(r -> L2_distance_squared_between_kernels(r), 1.01, 10.0, Optim.Brent())
    weak_markovian.r_N = Optim.minimizer(result)
    return nothing
end
