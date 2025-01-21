using CaputoDiffEq
using Test

include("reference_solutions/Caputo_linear_nonhomogeneous.jl")

@testset "linear non-homogeneous scalar" begin
    α = 0.5
    T = 1.0
    dt = 2.0^(-8)

    f, u0, u_exact = exact_solution_Caputo_linear_nonhomogeneous(α)

    prob = CaputoDEProblem(f, u0, α, T)
    algs = [ExplicitEuler(dt), PredictorCorrector(dt)]

    for alg in algs
        sol = solve(prob, alg)
        test_result = @test maximum(abs.(sol.u - u_exact.(sol.t))) < 2e-2
        if !(test_result isa Test.Pass)
            @info "test did not pass, printing debug info"
            @show alg
        end
    end
end

using LinearAlgebra
@testset "linear non-homogeneous vector" begin
    α = 0.5
    T = 1.0
    dt = 2.0^(-8)

    f, u0, u_exact = exact_solution_Caputo_linear_nonhomogeneous(α)

    F = (U, p, t) -> [f(u, p, t) for u in U]
    U0 = [u0, u0]
    U_exact = t -> [u_exact(t), u_exact(t)]
    prob = CaputoDEProblem(F, U0, α, T)
    algs = [ExplicitEuler(dt), PredictorCorrector(dt)]

    for alg in algs
        sol = solve(prob, alg)
        test_result = @test maximum(norm.(sol.u - U_exact.(sol.t))) < 2e-2
        if !(test_result isa Test.Pass)
            @info "test did not pass, printing debug info"
            @show alg
        end
    end
end