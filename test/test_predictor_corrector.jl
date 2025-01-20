using CaputoDiffEq
using Test

include("reference_solutions/Caputo_linear_nonhomogeneous.jl")

@testset "predictor_corrector" begin
    α = 0.5
    T = 1.0
    dt = 2.0^(-8)

    f, u0, u_exact = exact_solution_Caputo_linear_nonhomogeneous(α)

    prob = CaputoDEProblem(f, u0, α, T)
    alg = PredictorCorrector(dt)
    sol = solve(prob, alg)

    @test maximum(abs.(sol.u - u_exact.(sol.t))) < 2e-2
end