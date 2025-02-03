
module CaputoDiffEq

include("integral/RLIntegral.jl")

# Weak local approximation
include("weak_local/weak_local.jl")

# ODEs
export CaputoODEProblem, CaputoODESolution

using DiffEqBase
"""
    CaputoODEProblem(f::Function, u0::Array, T::Number)

C^D^α u (t) = f(u(t),p,t)
u(0) = u_0
for t in (0.0, T)
"""
struct CaputoODEProblem{uType,αType<:Number,tType<:Number,pType}
    f::Function # f(u::uType,p::pType,t::tType)  
    u0::uType
    α::αType
    T::tType
    p::pType
    function CaputoODEProblem(
        f::Function,
        u0::uType,
        α::αType,
        T::tType,
    ) where {uType,αType,tType}
        return new{uType,αType,tType,Nothing}(f, u0, α, T, nothing)
    end
    function CaputoODEProblem(
        f::Function,
        u0::uType,
        α::αType,
        T::tType,
        p::pType,
    ) where {uType,αType,tType,pType}
        return new{uType,αType,tType,pType}(f, u0, α, T, p)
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
include("ODEs/fixed_step/explicit_Euler.jl")
include("ODEs/fixed_step/predictor_corrector.jl")
include("ODEs/fixed_step/RungeKutta.jl")
include("ODEs/weak_local.jl")

abstract type CaputoOrdinaryDiffEqAdaptativeAlgorithm end
export CaputoOrdinaryDiffEqAdaptativeAlgorithm

include("ODEs/adaptative/explicit_Euler_adaptative.jl")

end # module CaputoDiffEq
