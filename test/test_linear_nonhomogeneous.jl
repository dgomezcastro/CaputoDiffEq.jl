@testset "Adams exact forcing and initial conditions" begin
    for α in (0.2, 0.5, 0.9, 1.0), constructor in (ExplicitEuler, PredictorCorrector)
        for mesh in (0.3, [0.0, 0.025, 0.2, 0.71, 1.0])
            prob = CaputoODEProblem((u, p, t) -> p, 2.0, α, 1.0, 1.3)
            sol = solve(prob, constructor(mesh))
            expected = 2 .+ 1.3 .* sol.t .^ α ./ gamma(α + 1)
            @test sol.t[1] == 0.0
            @test sol.t[end] == 1.0
            @test all(diff(sol.t) .> 0)
            @test maximum(sol.t) <= 1.0
            @test sol.u ≈ expected rtol=3e-12
        end
    end

    for constructor in (ExplicitEuler, PredictorCorrector)
        # The state, fractional-order, and time types need not coincide.
        prob = CaputoODEProblem((u, p, t) -> 1, 2, Float32(0.5), 1)
        sol = solve(prob, constructor(0.3))
        @test sol.u ≈ 2 .+ sol.t .^ 0.5 ./ gamma(1.5) rtol=3e-7
        @test sol.t[end] == 1

        complex_prob = CaputoODEProblem((u, p, t) -> p, 1 + 2im, 0.6, 1.0, 2 - im)
        complex_sol = solve(complex_prob, constructor(0.3))
        @test complex_sol.u ≈ (1 + 2im) .+ (2 - im) .* complex_sol.t .^ 0.6 ./ gamma(1.6) rtol=3e-12

        initial = [1.0, -2.0]
        vector_prob = CaputoODEProblem((u, p, t) -> p, initial, 0.6, 1.0, [2.0, 3.0])
        vector_sol = solve(vector_prob, constructor([0.0, 0.03, 0.2, 0.8, 1.0]))
        @test all(isapprox(u, initial + t^0.6 / gamma(1.6) * [2.0, 3.0]; rtol=3e-12)
                  for (u, t) in zip(vector_sol.u, vector_sol.t))
        @test initial == [1.0, -2.0]
        @test vector_sol.u[1] !== vector_sol.u[2]

        empty_prob = CaputoODEProblem((u, p, t) -> -u, 2.0, 0.6, 0.0)
        empty_sol = solve(empty_prob, constructor(0.3))
        @test empty_sol.t == [0.0]
        @test empty_sol.u == [2.0]
        short_prob = CaputoODEProblem((u, p, t) -> 1.0, 2.0, 0.6, 0.1)
        @test solve(short_prob, constructor(0.3)).t == [0.0, 0.1]
    end
end

@testset "Nonautonomous forcing and convergence" begin
    α = 0.6
    # AM2 integrates affine right-hand-side data exactly, including on a graded mesh.
    grid = [0.0, 0.001, 0.03, 0.2, 0.8, 1.0]
    prob = CaputoODEProblem((u, p, t) -> p * t, 2.0, α, 1.0, 1.7)
    sol = solve(prob, PredictorCorrector(grid))
    @test sol.u ≈ 2 .+ 1.7 .* sol.t .^ (α + 1) ./ gamma(α + 2) rtol=4e-12

    # At alpha=1 these are the classical Euler and explicit trapezoidal methods.
    ordinary = CaputoODEProblem((u, p, t) -> -u, 2.0, 1.0, 1.0)
    for (constructor, minimum_ratio) in ((ExplicitEuler, 1.9), (PredictorCorrector, 3.8))
        errors = [abs(solve(ordinary, constructor(1 / n)).u[end] - 2exp(-1)) for n in (32, 64)]
        @test errors[2] < errors[1] / minimum_ratio
        @test errors[2] < 0.006
    end

    # E_{1/2}(-sqrt(t)) = exp(t) erfc(sqrt(t)); no reference solver is involved.
    exact(t) = 1 + exp(t) * erfc(sqrt(t))
    fractional = CaputoODEProblem((u, p, t) -> 1 - u, 2.0, 0.5, 1.0)
    for constructor in (ExplicitEuler, PredictorCorrector)
        errors = Float64[]
        for n in (64, 128)
            sol = solve(fractional, constructor(1 / n))
            push!(errors, maximum(abs.(sol.u .- exact.(sol.t))))
        end
        @test errors[2] < errors[1] / 1.3
        @test errors[2] < 0.01
    end
end

@testset "Adams invalid inputs" begin
    prob = CaputoODEProblem((u, p, t) -> -u, 1.0, 0.6, 1.0)
    for constructor in (ExplicitEuler, PredictorCorrector)
        @test_throws ArgumentError solve(prob, constructor(0.0))
        @test_throws ArgumentError solve(prob, constructor(-0.1))
        @test_throws ArgumentError solve(prob, constructor([0.0, 0.2, 0.2, 1.0]))
        @test_throws ArgumentError solve(prob, constructor([0.1, 0.2, 1.0]))
        @test_throws ArgumentError solve(prob, constructor([0.0, 0.2, 0.9]))
    end
    @test_throws ArgumentError CaputoODEProblem((u, p, t) -> u, 1.0, 0.0, 1.0)
    @test_throws ArgumentError CaputoODEProblem((u, p, t) -> u, 1.0, 1.1, 1.0)
    @test_throws ArgumentError CaputoODEProblem((u, p, t) -> u, 1.0, 0.5, -1.0)
end
