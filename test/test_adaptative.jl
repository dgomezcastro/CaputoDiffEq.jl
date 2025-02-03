using CaputoDiffEq

using Test


# Uncomment for debugging purpouses
include("reference_solutions/Caputo_linear_nonhomogeneous.jl")

α = 0.5
T = 1.0

@testset "linear non-homogeneous scalar explicit Euler adaptative" begin
    f, u0, u_exact = exact_solution_Caputo_linear_nonhomogeneous(α)

    prob = CaputoODEProblem(f, u0, α, T)

    alg = ExplicitEulerAdaptative(α = α)
    sol = solve(prob, alg)
    error = maximum(abs.(sol.u - u_exact.(sol.t))) / maximum(abs.(u_exact.(sol.t)))
    test_result = @test error < 3e-2
    if !(test_result isa Test.Pass)
        @info "test did not pass, printing debug info"
        @show alg
    end

    dts = [sol.t[k+1] - sol.t[k] for k = 1:length(sol.t)-1]

    @test maximum(dts) - minimum(dts) > 1e-8

end
