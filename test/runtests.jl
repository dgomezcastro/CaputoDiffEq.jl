using CaputoDiffEq
using Test
using SpecialFunctions
using LinearAlgebra
using OrdinaryDiffEq

include("test_RLintegral.jl")
include("test_linear_nonhomogeneous.jl")
include("test_adaptative.jl")
include("test_vector_states.jl")
include("test_weak_local.jl")
include("test_kernel_weights.jl")
include("test_RungeKutta.jl")
