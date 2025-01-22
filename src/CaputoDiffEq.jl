
module CaputoDiffEq

export CaputoODEProblem, CaputoDESolution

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
struct CaputoDESolution{uType,tType}
    u::uType
    t::tType
end

abstract type CaputoDiffEqAlgorithm end

import OrdinaryDiffEq: solve
export solve
include("algorithms/explicit_Euler.jl")
include("algorithms/predictor_corrector.jl")
include("algorithms/weak_local/weak_local.jl")

end # module CaputoDiffEq
