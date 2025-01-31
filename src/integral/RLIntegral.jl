export RLIntegral_generalized_piecewise_constant,
    RLIntegral_piecewise_linear_uniform_mesh, RLIntegral_piecewise_linear_of_function
# RLIntegral_generalized_piecewise_linear,

using SpecialFunctions

""" 
Computes the Riemann-Liouville integral I^alpha by piece-wise constant interpolation
\$\\sum (f(t_i) + f(t_{i+1}))/2 \\int_{t_i}^{t_{i+1}} K(T-s) ds\$.
"""
function RLIntegral_generalized_piecewise_constant(
    α::Float64,
    T::tType,
    t::Union{Vector{tType},SubArray{tType}},
    f::Union{Vector{fType},SubArray{fType}},
)::fType where {tType,fType}
    k = length(f)
    if length(t) != k
        error("length (t)  must be length(f)")
    end
    if T < t[end]
        error("T must be larger than t[end]")
    end

    if k == 0
        error("Empty f")
    elseif k == 1
        result = 0.0
    elseif k > 1
        summands = ((f[j] + f[j+1]) * ((T - t[j])^α - (T - t[j+1])^α) for j = 1:k-1)
        result = sum(summands) / (2 * gamma(α + 1.0))
    end
    return result
end

function RLIntegral_piecewise_constant(
    α::Float64,
    t::Union{Vector{tType},SubArray{tType}},
    f::Union{Vector{fType},SubArray{fType}},
)::fType where {fType,tType}
    return RLIntegral_generalized_piecewise_constant(α, t[end], t, f)
end

# function RLIntegral_generalized_piecewise_linear(
#     α::Float64,
#     T::tType,
#     t::Vector{tType},
#     f::Vector{fType},
# )::fType where {tType,fType}
#     k = length(f)
#     if length(t) != k
#         error("length (t)  must be length(f)")
#     end
#     if T < t[end]
#         error("T must be larger than t[end]")
#     end

#     if k == 0
#         error("Empty f")
#     elseif k <= 2
#         result = 0.0
#     elseif k > 2
#         A(i) =
#             (
#                 -((T - t[i])^(α + 1) - (T - t[i+1])^(α + 1)) / (α + 1) +
#                 (T - t[i]) * ((T - t[i])^(α) - (T - t[i+1])^(α)) / α
#             ) / (t[i+1] - t[i])
#         B(i) =
#             (
#                 ((T - t[i])^(α + 1) - (T - t[i+1])^(α + 1)) / (α + 1) +
#                 -(t[i+1] - T) * ((T - t[i])^(α) - (T - t[i+1])^(α)) / α
#             ) / (t[i+1] - t[i])

#         summands = (f[j] * (A(j - 1) + B(j)) for j = 2:k-1)
#         result = (B(1) * f[1] + sum(summands) + A(k - 1) * f[k]) / gamma(α)
#     end
#     return result
# end

# function RLIntegral_piecewise_linear(
#     α::Float64,
#     t::Vector{tType},
#     f::Vector{fType},
# )::fType where {fType,tType}
#     return RLIntegral_generalized_piecewise_linear(α, t[end], t, f)
# end

function RLIntegral_piecewise_linear_uniform_mesh(
    α::Float64,
    T::tType,
    dt::tType,
    f::Union{Vector{fType},SubArray{fType}}, #[f(0.0), ⋯ , f((m-1)*dt)], m = length(f)
)::fType where {fType,tType}
    k = ceil(Int64, T / dt) - 1 # t_0 = 0, t_1 = dt, ..., t_{k+1} = T
    m = length(f)
    C1 = dt^α / gamma(α + 2.0)

    if m > k + 2
        error("Integral cannot computed past the value of f")
    elseif m == 1 || m == 2
        result = 0.0
    elseif 3 ≤ m ≤ k + 1
        a = C1 * ((k - 1)^(α + 1.0) - (k - 1 - α) * k^α)
        summands = (
            ((k - j + 2)^(α + 1) + (k - j)^(α + 1) - 2 * (k - j + 1)^(α + 1)) * f[j+1] for
            j = 0:m-1
        )
        result = a * f[1] + C1 * sum(summands)
    elseif m == k + 2
        a = C1 * ((k - 1)^(α + 1.0) - (k - 1 - α) * k^α)
        summands = (
            ((k - j + 2)^(α + 1) + (k - j)^(α + 1) - 2 * (k - j + 1)^(α + 1)) * f[j+1] for
            j = 0:m-2
        )
        result = a * f[1] + C1 * sum(summands) + C1 * f[m]
    end
    return result
end

function RLIntegral_piecewise_linear_of_function(
    α::Float64,
    T::tType,
    dt::tType,
    f::Function,
) where {tType}
    k = ceil(Int64, T / dt) - 1 # t_0 = 0, t_1 = dt, ..., t_{k+1} = T
    C1 = dt^α / gamma(α + 2.0)

    a = C1 * ((k - 1)^(α + 1.0) - (k - 1 - α) * k^α)
    summands = (
        ((k - j + 2)^(α + 1) + (k - j)^(α + 1) - 2 * (k - j + 1)^(α + 1)) * f(j * dt) for
        j = 0:k
    )
    result = a * f(0.0) + C1 * sum(summands) + C1 * f(T)
    return result
end
