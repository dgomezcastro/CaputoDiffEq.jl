# Shared product-integration implementation of the paper's AB1 and AM2 weights.
# The corrector uses a predictor only at the new node; every earlier right-hand
# side remains in the history, including the value at t = 0.

_floating_state(x::Number) = float(x)
function _floating_state(x::AbstractArray{<:Number})
    isempty(x) && throw(ArgumentError("the initial state must not be empty"))
    return float.(x)
end
_floating_state(x) = throw(ArgumentError("u0 must be a number or a numeric array"))
_copy_state(x::Number) = x
_copy_state(x::AbstractArray) = copy(x)
_state_norm(x::Number) = abs(x)
_state_norm(x::AbstractArray) = norm(x)

# The message names the state and, when given, its time. It is built only when
# the check fails, so that formatting the time costs nothing in a normal step.
function _check_finite_state(x, context, t = nothing)
    finite = x isa Number ? isfinite(x) : x isa AbstractArray && all(isfinite, x)
    finite || _throw_nonfinite(x, context, t)
    return x
end

@noinline function _throw_nonfinite(x, context, t)
    subject = t === nothing ? context : "$context at t=$t"
    throw(DomainError(x, "$subject must contain only finite numbers"))
end

function _check_rhs_shape(u, g)
    if u isa Number
        g isa Number || throw(DimensionMismatch("f must return a scalar for scalar u0"))
    else
        g isa AbstractArray && axes(g) == axes(u) ||
            throw(DimensionMismatch("f must return an array with the same axes as u0"))
    end
    return g
end

function _initial_state_data(prob, t0)
    g0 = _check_rhs_shape(prob.u0, prob.f(prob.u0, prob.p, t0))
    _check_finite_state(g0, "initial right-hand side")
    # Promote integer data and, when needed, real initial data with complex f.
    u0 = prob.u0 + zero(float(prob.α) + t0) * g0
    return _copy_state(u0), _copy_state(convert(typeof(u0), g0))
end

# Stored right-hand-side values are copied, so that a value returned by `f`
# cannot alias a later one. A value that is used once and then discarded,
# such as the forcing at the predictor, does not need the copy.
function _rhs(prob, u, t; copy::Bool = true)
    g = _check_rhs_shape(u, prob.f(u, prob.p, t))
    _check_finite_state(g, "right-hand side", t)
    g = convert(typeof(u), g)
    return copy ? _copy_state(g) : g
end

# Work arrays allocated once per solve. A state that is not an `Array` uses
# freshly computed values instead, as a scalar does.
_state_buffer(x) = nothing
_state_buffer(x::Array) = similar(x)

"""Return a copy of `x`, written into `buffer` when there is one."""
_copy_state!(::Nothing, x) = _copy_state(x)
_copy_state!(buffer::Array, x) = copyto!(buffer, x)

"""Return `a - b`, written into `buffer` when there is one."""
_difference!(::Nothing, a, b) = a - b
function _difference!(buffer::Array, a, b)
    @inbounds for k in eachindex(buffer, a, b)
        buffer[k] = a[k] - b[k]
    end
    return buffer
end

function _validate_step(dt)
    dt isa Real && isfinite(dt) && dt > 0 ||
        throw(ArgumentError("the time step must be finite and positive"))
    return dt
end

"""Internal mesh constructor: keep every interval positive and stop exactly at T."""
function _time_grid(T::Real, dt::Real)
    isfinite(T) && T >= 0 || throw(ArgumentError("T must be finite and non-negative"))
    _validate_step(dt)
    TT = promote_type(typeof(float(T)), typeof(float(dt)))
    endpoint, h = TT(T), TT(dt)
    endpoint == 0 && return TT[zero(TT)]
    ratio = endpoint / h
    isfinite(ratio) && ratio < typemax(Int) ||
        throw(ArgumentError("the requested time grid is too large"))
    n = ceil(Int, ratio)
    t = TT[zero(TT)]
    sizehint!(t, n + 1)
    for k in 1:n-1
        tk = TT(k) * h
        tk < endpoint || break
        tk > t[end] || throw(ArgumentError("the time grid is not representable at this precision"))
        push!(t, tk)
    end
    push!(t, endpoint)
    return t
end

function _time_grid(T::Real, grid::AbstractVector)
    isfinite(T) && T >= 0 || throw(ArgumentError("T must be finite and non-negative"))
    Base.require_one_based_indexing(grid)
    isempty(grid) && throw(ArgumentError("the prescribed grid must not be empty"))
    all(x -> x isa Real && isfinite(x), grid) ||
        throw(ArgumentError("the prescribed grid must contain finite real times"))
    TT = typeof(float(T))
    for value in grid
        TT = promote_type(TT, typeof(float(value)))
    end
    t = TT.(grid)
    t[1] == 0 || throw(ArgumentError("the prescribed grid must start at zero"))
    t[end] == T || throw(ArgumentError("the prescribed grid must end at T"))
    all(i -> t[i+1] > t[i], 1:length(t)-1) ||
        throw(ArgumentError("the prescribed grid must be strictly increasing"))
    return t
end

function _adams_cache(α, h, n, corrector, invgammaα1)
    if corrector
        return [_rl_cell_weights(α, j * h, zero(h), h, invgammaα1) for j in 1:n]
    end
    return [_rl_mass(α, j * h, zero(h), h, invgammaα1) for j in 1:n]
end

# History updates. A scalar state uses the plain expressions below. A state
# stored in an `Array` is updated in place, in one pass over its components
# per history cell, so the weights of a cell are computed once and shared by
# all components. Each component sees the same floating-point operations, in
# the same order, as a scalar solve, so stacking independent scalar equations
# into one vector problem reproduces their separate solutions exactly.

"""Return `y + a*x`, overwriting `y` when it is an `Array`."""
_add_scaled(y, a, x) = y + a * x
function _add_scaled(y::Array, a, x)
    @inbounds @simd for k in eachindex(y, x)
        y[k] += a * x[k]
    end
    return y
end

"""Add an interior history cell to the AB1 predictor and the AM2 corrector."""
function _pc_cell(predictor, value, left, right, current, next)
    predictor += (left + right) * current
    value += left * current
    value += right * next
    return predictor, value
end
function _pc_cell(predictor::Array, value::Array, left, right, current, next)
    weight = left + right
    @inbounds @simd for k in eachindex(predictor, value, current, next)
        x = current[k]
        predictor[k] += weight * x
        value[k] = (value[k] + left * x) + right * next[k]
    end
    return predictor, value
end

"""Add the newest history cell. Its right value is the predictor, added later."""
function _pc_last_cell(predictor, value, left, right, current)
    predictor += (left + right) * current
    value += left * current
    return predictor, value
end
function _pc_last_cell(predictor::Array, value::Array, left, right, current)
    weight = left + right
    @inbounds @simd for k in eachindex(predictor, value, current)
        x = current[k]
        predictor[k] += weight * x
        value[k] += left * x
    end
    return predictor, value
end

# The AB1 and PC history sums are separate functions so that each is compiled
# for its own loop. `buffer` is an optional work array from `_state_buffer`,
# reused for the predictor at every step of a solve.
function _adams_step(prob, u0, t, tnew, g, corrector;
                     cache = nothing, invgammaα1 = inv(gamma(prob.α + 1)), buffer = nothing)
    if corrector
        value = _pc_step(prob, u0, t, tnew, g, cache, invgammaα1, buffer)
    else
        value = _ab1_step(prob, u0, t, tnew, g, cache, invgammaα1)
    end
    return _check_finite_state(value, "solution", tnew)
end

# The finiteness check stays with the caller: checking inside this function
# made its history loop markedly slower on a nonuniform mesh.
@noinline function _ab1_step(prob, u0, t, tnew, g, cache, invgammaα1)
    n = length(t)
    value = _copy_state(u0)
    for i in 1:n
        right_endpoint = i == n ? tnew : t[i+1]
        mass = cache === nothing ?
            _rl_mass(prob.α, tnew, t[i], right_endpoint, invgammaα1) : cache[n-i+1]
        value = _add_scaled(value, mass, g[i])
    end
    return value
end

function _pc_step(prob, u0, t, tnew, g, cache, invgammaα1, buffer)
    n = length(t)
    value = _copy_state(u0)
    predictor = _copy_state!(buffer, u0)
    for i in 1:n-1
        left, right = cache === nothing ?
            _rl_cell_weights(prob.α, tnew, t[i], t[i+1], invgammaα1) : cache[n-i+1]
        predictor, value = _pc_cell(predictor, value, left, right, g[i], g[i+1])
    end
    left, diagonal = cache === nothing ?
        _rl_cell_weights(prob.α, tnew, t[n], tnew, invgammaα1) : cache[1]
    predictor, value = _pc_last_cell(predictor, value, left, diagonal, g[n])
    _check_finite_state(predictor, "predictor", tnew)
    return _add_scaled(value, diagonal, _rhs(prob, predictor, tnew; copy = false))
end

function _solve_adams(prob, mesh, corrector)
    t = _time_grid(prob.T, mesh)
    length(t) == 1 && return CaputoODESolution([_copy_state(prob.u0)], t)
    u0, g0 = _initial_state_data(prob, t[1])
    u = Vector{typeof(u0)}(undef, length(t))
    g = Vector{typeof(g0)}(undef, length(t))
    u[1], g[1] = u0, g0
    # On a uniform mesh the convolution weights depend only on the lag.
    # Precompute them once; a shortened final interval uses the general weights.
    h = mesh isa Real ? convert(eltype(t), mesh) : nothing
    invgammaα1 = inv(gamma(prob.α + 1))
    cache = h === nothing ? nothing : _adams_cache(prob.α, h, length(t)-1, corrector, invgammaα1)
    buffer = corrector ? _state_buffer(u0) : nothing
    # Paper node k is stored at Julia index k+1.
    for k in 1:length(t)-1
        rowcache = h !== nothing && t[k+1] == k * h ? cache : nothing
        u[k+1] = _adams_step(prob, u0, @view(t[1:k]), t[k+1], @view(g[1:k]),
                            corrector; cache = rowcache, invgammaα1, buffer)
        g[k+1] = _rhs(prob, u[k+1], t[k+1])
    end
    return CaputoODESolution(u, t)
end
