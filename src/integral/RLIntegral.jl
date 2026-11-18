export RLIntegral_generalized_piecewise_constant, RLIntegral_piecewise_constant,
    RLIntegral_generalized_piecewise_linear, RLIntegral_piecewise_linear,
    RLIntegral_piecewise_linear_uniform_mesh, RLIntegral_piecewise_linear_of_function

using SpecialFunctions

# Difference (x+h)^p-x^p without cancellation when a history cell is short.
function _rl_power_difference(x, h, p)
    x == 0 && return h^p
    q = h / x
    if q <= 1
        return x^p * expm1(p * log1p(q))
    end
    logratio = isfinite(q) ? log1p(q) : log(x + h) - log(x)
    return (x + h)^p * (-expm1(-p * logratio))
end

# Integral of K_alpha(T-s) on [a,b]. The callers validate the grid once.
function _rl_mass(α, T, a, b, invgammaα1 = inv(gamma(α + 1)))
    return _rl_power_difference(T - b, b - a, α) * invgammaα1
end

# The two positive hat weights on one cell. They sum to _rl_mass. In the
# distant history use a convergent binomial series, avoiding subtraction of
# nearly equal first moments. On the final cell the weights are explicit.
function _rl_cell_weights(α, T, a, b, invgammaα1 = inv(gamma(α + 1)))
    h = b - a
    x = T - b
    if x == 0
        mass = h^α * invgammaα1
        return mass * α / (α + 1), mass / (α + 1)
    elseif α == 1
        return h / 2, h / 2
    end
    q = h / x
    if q <= 0.25
        coefficient = one(float(α + q))
        left = coefficient / 2
        right = coefficient / 2
        for n = 1:128
            coefficient *= (α - n) * q / n
            dl = coefficient / (n + 2)
            dr = coefficient / ((n + 1) * (n + 2))
            left += dl
            right += dr
            max(abs(dl), abs(dr)) <= eps(float(one(left))) * max(abs(left), abs(right)) && break
        end
        scale = h * x^(α - 1) * α * invgammaα1
        return scale * left, scale * right
    end
    difference = _rl_power_difference(x, h, α)
    firstmoment = _rl_power_difference(x, h, α + 1)
    left = (firstmoment / (α + 1) - x * difference / α) * α * invgammaα1 / h
    right = difference * invgammaα1 - left
    return left, right
end

function _validate_rl_data(α, T, t, values)
    isfinite(α) && α > 0 || throw(ArgumentError("α must be finite and positive"))
    isfinite(T) && T >= 0 || throw(ArgumentError("T must be finite and nonnegative"))
    isempty(values) && throw(ArgumentError("values must not be empty"))
    length(t) == length(values) || throw(DimensionMismatch("t and values must have the same length"))
    Base.require_one_based_indexing(t, values)
    all(isfinite, t) || throw(ArgumentError("mesh points must be finite"))
    t[1] >= 0 || throw(ArgumentError("mesh points must be nonnegative"))
    all(i -> t[i + 1] > t[i], 1:length(t)-1) ||
        throw(ArgumentError("mesh points must be strictly increasing"))
    T >= t[end] || throw(ArgumentError("T must be at least t[end]"))
    return nothing
end

"""
    RLIntegral_generalized_piecewise_constant(α, T, t, values)

Integrate the endpoint-averaged constant value `(values[i]+values[i+1])/2`
on every cell `[t[i],t[i+1]]` against `K_α(T-s)`. Only the supplied history
`[t[1],t[end]]` is integrated. This legacy routine is **not** the left-endpoint
AB1 quadrature and is not exact for affine data when `α != 1`.
"""
function RLIntegral_generalized_piecewise_constant(α::Real, T::Real,
    t::AbstractVector, values::AbstractVector)
    _validate_rl_data(α, T, t, values)
    result = zero(float(α)) * first(values)
    invgammaα1 = inv(gamma(α + 1))
    for i = 1:length(t)-1
        result += (_rl_mass(α, T, t[i], t[i + 1], invgammaα1) / 2) * (values[i] + values[i + 1])
    end
    return result
end

function RLIntegral_piecewise_constant(α::Real, t::AbstractVector, values::AbstractVector)
    isempty(t) && throw(ArgumentError("mesh must not be empty"))
    return RLIntegral_generalized_piecewise_constant(α, t[end], t, values)
end

"""
    RLIntegral_generalized_piecewise_linear(α, T, t, values)

Integrate the continuous piecewise linear interpolant of `values` on the
strictly increasing mesh `t`, against `K_α(T-s)`. The integration range is
`[t[1],t[end]]`, and `T >= t[end]` allows evaluation of a past-history term.
The first cell is included. Real, complex, and array-valued data are supported.
"""
function RLIntegral_generalized_piecewise_linear(α::Real, T::Real,
    t::AbstractVector, values::AbstractVector)
    _validate_rl_data(α, T, t, values)
    result = zero(float(α)) * first(values)
    invgammaα1 = inv(gamma(α + 1))
    for i = 1:length(t)-1
        left, right = _rl_cell_weights(α, T, t[i], t[i + 1], invgammaα1)
        result += left * values[i] + right * values[i + 1]
    end
    return result
end

function RLIntegral_piecewise_linear(α::Real, t::AbstractVector, values::AbstractVector)
    isempty(t) && throw(ArgumentError("mesh must not be empty"))
    return RLIntegral_generalized_piecewise_linear(α, t[end], t, values)
end

"""
    RLIntegral_piecewise_linear_uniform_mesh(α, T, dt, values)

Integrate nodal values at `0, dt, 2dt, ...` up to the last supplied node.
When all nodes up to `T` are supplied, the last cell is shortened to end
exactly at `T`. For unambiguous nonuniform or partial-history data use
`RLIntegral_generalized_piecewise_linear` directly.
"""
function RLIntegral_piecewise_linear_uniform_mesh(α::Real, T::Real, dt::Real,
    values::AbstractVector)
    t = _time_grid(T, dt)
    isempty(values) && throw(ArgumentError("values must not be empty"))
    length(values) <= length(t) || throw(DimensionMismatch("more values than mesh nodes up to T"))
    return RLIntegral_generalized_piecewise_linear(α, T, view(t, 1:length(values)), values)
end

function RLIntegral_piecewise_linear_of_function(α::Real, T::Real, dt::Real, f)
    t = _time_grid(T, dt)
    return RLIntegral_generalized_piecewise_linear(α, T, t, f.(t))
end
