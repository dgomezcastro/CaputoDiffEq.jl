export ExplicitEulerAdaptative, ExplicitEulerAdaptive

"""
    ExplicitEulerAdaptative(; α, ε=1e-5, dtmax=Inf, n_max=10_000,
                             initial_indicator=nothing, norm=LinearAlgebra.norm)
    ExplicitEulerAdaptive(; kwargs...)

The paper's heuristic adaptive AB1 controller. With
`q_k = norm(G_k-G_{k-1}) / h_{k-1}^α`, it chooses
`h_k = min(T-t_k, dtmax, (ε/q_k)^(1/α))` and uses the full AB1 history.
A zero indicator imposes no tolerance-based step restriction.

`norm` measures the indicators of a vector state. It should be a norm on the
state space, so that scaling it by a constant is equivalent to rescaling `ε`.
The default is the Euclidean norm, which is the absolute value for a scalar.
A weighted norm lets the components that matter most for a derived quantity
control the step, for instance when independent equations are stacked into
one vector problem on a common mesh.

`initial_indicator` optionally supplies `q_0 = norm(f_u(u0,0)f(u0,0)) /
gamma(α+1)`. By default a centred directional difference estimates it.
The tolerance is an indicator scale, not a proved global error bound:
vanishing indicators can miss time-dependent forcing. Use a suitable `dtmax`,
and refine that cap for a convergence study. Failure to reach `T` within
`n_max` accepted steps, or inability to advance time, raises an error.
"""
struct ExplicitEulerAdaptative{A,E,D,I,N} <: CaputoOrdinaryDiffEqAdaptativeAlgorithm
    α::A
    ε::E
    dtmax::D
    n_max::Int
    initial_indicator::I
    norm::N
    function ExplicitEulerAdaptative(; α::Real, ε::Real = 1e-5,
                                     dtmax::Real = Inf, n_max::Integer = 10_000,
                                     initial_indicator = nothing, norm = LinearAlgebra.norm)
        _validate_adaptive_options(α, ε, dtmax, n_max, initial_indicator)
        new{typeof(float(α)),typeof(float(ε)),typeof(float(dtmax)),typeof(initial_indicator),
            typeof(norm)}(float(α), float(ε), float(dtmax), Int(n_max), initial_indicator, norm)
    end
end
const ExplicitEulerAdaptive = ExplicitEulerAdaptative

function _validate_adaptive_options(α, ε, dtmax, n_max, initial_indicator)
    isfinite(α) && 0 < α <= 1 || throw(ArgumentError("α must satisfy 0 < α ≤ 1"))
    isfinite(ε) && ε > 0 || throw(ArgumentError("ε must be finite and positive"))
    !isnan(dtmax) && dtmax > 0 || throw(ArgumentError("dtmax must be positive"))
    n_max > 0 || throw(ArgumentError("n_max must be a positive integer"))
    if initial_indicator !== nothing
        initial_indicator isa Real && isfinite(initial_indicator) && initial_indicator >= 0 ||
            throw(ArgumentError("initial_indicator must be a finite non-negative number"))
    end
    return nothing
end

function _check_adaptive_order(prob, alg)
    tolerance = 8 * max(eps(typeof(float(prob.α))), eps(typeof(float(alg.α))))
    isapprox(prob.α, alg.α; rtol = tolerance, atol = 0) ||
        throw(ArgumentError("α for the problem and adaptive method must match"))
end

"""Evaluate the algorithm's norm and check that it returns a nonnegative number."""
function _indicator_norm(alg, x)
    value = alg.norm(x)
    value isa Real && !isnan(value) && value >= 0 ||
        throw(DomainError(value, "the adaptive norm must return a nonnegative real number"))
    return value
end

function _startup_indicator(prob, alg, u0, g0, t0, invgammaα1)
    alg.initial_indicator !== nothing && return alg.initial_indicator
    magnitude = _state_norm(g0)
    iszero(magnitude) && return zero(magnitude)
    # The direction is normalised before differencing, avoiding a perturbation
    # proportional to the potentially very small or very large magnitude of f.
    # The perturbation uses the Euclidean norm; only the result is measured in
    # the algorithm's norm, which is homogeneous.
    scale = max(one(magnitude), _state_norm(u0))
    δ = cbrt(eps(typeof(float(scale)))) * scale
    direction = g0 / magnitude
    plus = _rhs(prob, u0 + δ * direction, t0)
    minus = _rhs(prob, u0 - δ * direction, t0)
    q0 = _indicator_norm(alg, plus - minus) * (magnitude / (2δ)) * invgammaα1
    isfinite(q0) || throw(DomainError(q0, "startup indicator is not finite; supply initial_indicator"))
    return q0
end

function _adaptive_time(t, T, dtmax, candidate)
    isnan(candidate) && throw(DomainError(candidate, "the proposed step is NaN"))
    h = convert(typeof(t), min(T - t, dtmax, candidate))
    h > 0 || error("adaptive step underflow: the proposed time step is not positive")
    tnew = h == T - t ? T : min(T, t + h)
    tnew > t || error("adaptive step underflow: time cannot advance at the working precision")
    return tnew
end

function _adaptive_state_data(prob, alg)
    _check_adaptive_order(prob, alg)
    TT = promote_type(typeof(float(prob.T)), typeof(alg.ε), typeof(alg.dtmax))
    t = TT[zero(TT)]
    T = TT(prob.T)
    if iszero(T)
        return T, t, [_copy_state(prob.u0)], nothing, nothing
    end
    u0, g0 = _initial_state_data(prob, t[1])
    return T, t, [u0], [g0], u0
end

# Preserve the earlier step helper for callers using it directly.
function step(alg::ExplicitEulerAdaptative, u0, t::AbstractVector, tnew::Real,
              g::AbstractVector)
    length(t) == length(g) || throw(DimensionMismatch("t and g must have equal lengths"))
    !isempty(t) && tnew > t[end] || throw(ArgumentError("tnew must exceed the last history time"))
    return _adams_step((α = alg.α,), u0, t, tnew, g, false)
end

function solve(prob::CaputoODEProblem, alg::ExplicitEulerAdaptative)
    T, t, u, g, u0 = _adaptive_state_data(prob, alg)
    iszero(T) && return CaputoODESolution(u, t)
    invgammaα1 = inv(gamma(prob.α + 1))
    q = _startup_indicator(prob, alg, u0, g[1], t[1], invgammaα1)
    difference = _state_buffer(u0)
    while t[end] < T
        length(t) - 1 < alg.n_max ||
            error("adaptive AB1 reached n_max=$(alg.n_max) before T; increase n_max or revise the controller")
        candidate = iszero(q) ? oftype(alg.ε, Inf) : (alg.ε / q)^(1 / prob.α)
        tnew = _adaptive_time(t[end], T, alg.dtmax, candidate)
        unew = _adams_step(prob, u0, t, tnew, g, false; invgammaα1)
        gnew = _rhs(prob, unew, tnew)
        q = _indicator_norm(alg, _difference!(difference, gnew, g[end])) / (tnew - t[end])^prob.α
        isfinite(q) || throw(DomainError(q, "adaptive indicator is not finite"))
        push!(t, tnew)
        push!(u, unew)
        push!(g, gnew)
    end
    return CaputoODESolution(u, t)
end
