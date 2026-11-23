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
