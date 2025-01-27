using CaputoDiffEq

using Test


# Uncomment for debugging purpouses
# include("reference_solutions/Caputo_linear_nonhomogeneous.jl")
# include("../src/ODEs/RungeKutta.jl")

α = 0.5
T = 1.0
dt = 2.0^(-12)

@testset "linear non-homogeneous scalar Runge-Kutta" begin
    f, u0, u_exact = exact_solution_Caputo_linear_nonhomogeneous(α)

    prob = CaputoODEProblem(f, u0, α, T)

    alg = RKSchemeLubichExample13(dt)
    sol = solve(prob, alg)
    error = maximum(abs.(sol.u - u_exact.(sol.t))) / maximum(abs.(u_exact.(sol.t)))
    test_result = @test error < 3e-2
    if !(test_result isa Test.Pass)
        @info "test did not pass, printing debug info"
        @show alg
    end

    # Order of convergence
    alg = RKSchemeLubichExample13(dt / 2)
    sol = solve(prob, alg)
    error_half = maximum(abs.(sol.u - u_exact.(sol.t)))
    @test log2(error / error_half) > 0.45
end
