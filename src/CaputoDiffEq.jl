module CaputoDiffEq

include("integral/RLIntegral.jl")
include("weak_local/weak_local.jl")

export CaputoODEProblem, CaputoODESolution

using DiffEqBase
using LinearAlgebra

"""
    CaputoODEProblem(f, u0, α, T[, p])

The initial-value problem `D_C^α u(t) = f(u(t), p, t)`, `u(0) = u0`,
on `[0,T]`, for `0 < α ≤ 1`. The right-hand side is out of place and must
return a scalar or an array of the same shape as `u0`. Real and complex
states are supported. The fractional memory starts at zero.
"""
struct CaputoODEProblem{uType,αType<:Real,tType<:Real,pType,F}
    f::F
    u0::uType
    α::αType
    T::tType
    p::pType
    function CaputoODEProblem(f, u0, α::Real, T::Real, p = nothing)
        isfinite(α) && 0 < α <= 1 ||
            throw(ArgumentError("α must be finite and satisfy 0 < α ≤ 1"))
        isfinite(T) && T >= 0 ||
            throw(ArgumentError("T must be finite and non-negative"))
        state = _floating_state(u0)
        _check_finite_state(state, "initial state")
        new{typeof(state),typeof(α),typeof(T),typeof(p),typeof(f)}(f, state, α, T, p)
    end
end

struct CaputoODESolution{uType,tType}
    u::uType
    t::tType
end

abstract type CaputoOrdinaryDiffEqAlgorithm end
export CaputoOrdinaryDiffEqAlgorithm

import OrdinaryDiffEq: solve
export solve
include("ODEs/adams_common.jl")
include("ODEs/fixed_step/explicit_Euler.jl")
include("ODEs/fixed_step/predictor_corrector.jl")
include("ODEs/fixed_step/RungeKutta.jl")
include("ODEs/weak_local.jl")

abstract type CaputoOrdinaryDiffEqAdaptativeAlgorithm end
const CaputoOrdinaryDiffEqAdaptiveAlgorithm = CaputoOrdinaryDiffEqAdaptativeAlgorithm
export CaputoOrdinaryDiffEqAdaptativeAlgorithm, CaputoOrdinaryDiffEqAdaptiveAlgorithm

include("ODEs/adaptative/explicit_Euler_adaptative.jl")
include("ODEs/adaptative/predictor_corrector_adaptative.jl")

end # module CaputoDiffEq
