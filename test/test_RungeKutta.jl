@testset "Experimental Volterra Runge–Kutta moments" begin
    α = 0.5
    for initial in (2.0, 1 + 2im, [1.0, -2.0])
        forcing = initial isa AbstractArray ? [2.0, 3.0] : 1.3 * one(initial)
        prob = CaputoODEProblem((u, p, t) -> p, initial, α, 1.0, forcing)
        sol = solve(prob, RKSchemeLubichExample13(0.3))
        @test sol.t[end] == 1.0
        @test all(diff(sol.t) .> 0)
        @test all(isapprox(u, initial + t^α / gamma(α + 1) * forcing; rtol=3e-12)
                  for (u, t) in zip(sol.u, sol.t))
    end

    # The normalized tableau integrates affine forcing, and the history is linear.
    prob = CaputoODEProblem((u, p, t) -> p * t, 2.0, α, 1.0, 1.3)
    sol = solve(prob, RKSchemeLubichExample13(0.3))
    @test sol.u ≈ 2 .+ 1.3 .* sol.t .^ (α + 1) ./ gamma(α + 2) rtol=4e-12

    empty = solve(CaputoODEProblem((u, p, t) -> -u, 2.0, α, 0.0), RKSchemeLubichExample13(0.3))
    @test empty.t == [0.0]
    @test empty.u == [2.0]
    @test_throws ArgumentError solve(prob, RKSchemeLubichExample13(0.0))
    @test_throws ArgumentError solve(CaputoODEProblem((u, p, t) -> -u, 2.0, 0.6, 1.0), RKSchemeLubichExample13(0.3))
end

@testset "Experimental Volterra Runge–Kutta refinement" begin
    # Use absolute errors on BOTH meshes: the original regression mixed
    # relative coarse error with absolute fine error and inflated its rate.
    exact(t) = 1 + exp(t) * erfc(sqrt(t))
    prob = CaputoODEProblem((u, p, t) -> 1 - u, 2.0, 0.5, 1.0)
    errors = Float64[]
    for n in (64, 128)
        sol = solve(prob, RKSchemeLubichExample13(1 / n))
        push!(errors, maximum(abs.(sol.u .- exact.(sol.t))))
    end
    @test errors[2] < errors[1] / 1.15
    @test errors[2] < 0.03
    # This check establishes refinement in this problem, not a general RK order theorem.
end
