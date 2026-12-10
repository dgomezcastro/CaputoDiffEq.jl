export PredictorCorrectorAdaptative, PredictorCorrectorAdaptive

"""
    PredictorCorrectorAdaptative(; α, ε=1e-5, dtmax=Inf, n_max=10_000,
                                  initial_indicator=nothing, norm=LinearAlgebra.norm)
    PredictorCorrectorAdaptive(; kwargs...)

Heuristic adaptive AB1-AM2 controller from the manuscript. It uses the same
startup indicator as `ExplicitEulerAdaptative`, repeats the first step
length once (subject to `dtmax` and `T`), and then estimates first and second
derivatives from the previous three right-hand-side values on their actual
nonuniform time intervals. Both Adams steps retain the full history.
`norm` measures the two indicators, as in `ExplicitEulerAdaptative`; the
default is the Euclidean norm.

The tolerance is an indicator scale, not a proved global error bound.
In particular, `dtmax=Inf` can miss forcing when the indicator vanishes;
refine a finite step cap when establishing convergence. A supplied
`initial_indicator` is `q0`, already divided by `gamma(α+1)`.
"""
struct PredictorCorrectorAdaptative{A,E,D,I,N} <: CaputoOrdinaryDiffEqAdaptativeAlgorithm
    α::A
    ε::E
    dtmax::D
    n_max::Int
    initial_indicator::I
    norm::N
    function PredictorCorrectorAdaptative(; α::Real, ε::Real = 1e-5,
                                          dtmax::Real = Inf, n_max::Integer = 10_000,
                                          initial_indicator = nothing, norm = LinearAlgebra.norm)
        _validate_adaptive_options(α, ε, dtmax, n_max, initial_indicator)
        new{typeof(float(α)),typeof(float(ε)),typeof(float(dtmax)),typeof(initial_indicator),
            typeof(norm)}(float(α), float(ε), float(dtmax), Int(n_max), initial_indicator, norm)
    end
end
const PredictorCorrectorAdaptive = PredictorCorrectorAdaptative

"""
First and second divided differences of the three newest forcing values,
written into `slope` and `curvature` when these are work arrays.
"""
function _divided_differences!(::Nothing, ::Nothing, newest, previous, oldest,
                               hlast, hprevious, span)
    slope = (newest - previous) / hlast
    return slope, 2 * (slope - (previous - oldest) / hprevious) / span
end
function _divided_differences!(slope::Array, curvature::Array, newest, previous, oldest,
                               hlast, hprevious, span)
    @inbounds for k in eachindex(slope, curvature, newest, previous, oldest)
        s = (newest[k] - previous[k]) / hlast
        slope[k] = s
        curvature[k] = 2 * (s - (previous[k] - oldest[k]) / hprevious) / span
    end
    return slope, curvature
end

function solve(prob::CaputoODEProblem, alg::PredictorCorrectorAdaptative)
    T, t, u, g, u0 = _adaptive_state_data(prob, alg)
    iszero(T) && return CaputoODESolution(u, t)
    invgammaα1 = inv(gamma(prob.α + 1))
    q0 = _startup_indicator(prob, alg, u0, g[1], t[1], invgammaα1)
    initial_candidate = iszero(q0) ? oftype(alg.ε, Inf) : (alg.ε / q0)^(1 / prob.α)
    h0 = oftype(T, min(T, alg.dtmax, initial_candidate))
    predictor, slope, curvature = _state_buffer(u0), _state_buffer(u0), _state_buffer(u0)
    while t[end] < T
        accepted = length(t) - 1
        accepted < alg.n_max ||
            error("adaptive predictor-corrector reached n_max=$(alg.n_max) before T; increase n_max or revise the controller")
        if accepted <= 1
            candidate = h0
        else
            hlast = t[end] - t[end-1]
            hprevious = t[end-1] - t[end-2]
            η1, η2 = _divided_differences!(slope, curvature, g[end], g[end-1], g[end-2],
                                           hlast, hprevious, t[end] - t[end-2])
            η1, η2 = _indicator_norm(alg, η1), _indicator_norm(alg, η2)
            isfinite(η1) && isfinite(η2) ||
                throw(DomainError((η1, η2), "adaptive derivative indicators are not finite"))
            hAB1 = iszero(η1) ? oftype(alg.ε, Inf) : alg.ε / (invgammaα1 * η1)
            hAM2 = iszero(η2) ? oftype(alg.ε, Inf) : sqrt(alg.ε / (invgammaα1 * η2))
            candidate = min(hAB1, hAM2)
        end
        tnew = _adaptive_time(t[end], T, alg.dtmax, candidate)
        unew = _adams_step(prob, u0, t, tnew, g, true; invgammaα1, buffer = predictor)
        gnew = _rhs(prob, unew, tnew)
        push!(t, tnew)
        push!(u, unew)
        push!(g, gnew)
    end
    return CaputoODESolution(u, t)
end
