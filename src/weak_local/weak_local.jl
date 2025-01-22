using SpecialFunctions, LinearAlgebra

export WeakLocalApproximation, WeakLocal

abstract type WeakLocalApproximation end

"""
    fractional_kernel(t,α)

Returns \$t^{α-1} / Γ(α)\$
"""
function fractional_kernel(t, α)::Float64
    return t^(α - 1) / gamma(α)
end

"""
    weak_markovian_kernel_from_weights(t::Float64, c::Vector, γ::Vector)::Float64
Computes \$\\sum_{i=1}^N c_i e^{-γ_i t}\$.
"""
function weak_markovian_kernel_from_weights(t::Float64, c::Vector, γ::Vector)::Float64
    return sum(c[n] * exp(-γ[n] * t) for n in eachindex(c))
end
function length_of_basis(weak_markovian::WeakLocalApproximation)::Int64
    c, _ = weights(weak_markovian)
    return length(c)
end

WEAK_MARKOVIAN_INTEGRATION_ϵ = 1e-5
export WEAK_MARKOVIAN_INTEGRATION_ϵ

export fractional_kernel, kernel, weights, L2_distance_squared
export WeakLocalApproximationJaber2019, WeakLocalApproximationBB2023

export length_of_basis

include("Jaber.jl")
include("BayerBreneis.jl")

