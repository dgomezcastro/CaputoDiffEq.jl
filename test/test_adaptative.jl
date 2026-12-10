@testset "Adaptive Adams controls and terminal time" begin
    α = 0.6
    for constructor in (ExplicitEulerAdaptative, PredictorCorrectorAdaptative)
        constant_prob = CaputoODEProblem((u, p, t) -> p, 2.0, α, 1.0, 1.3)
        sol = solve(constant_prob, constructor(α=α, ε=0.01, dtmax=0.3))
        @test sol.t[end] == 1.0
        @test all(diff(sol.t) .> 0)
        @test maximum(diff(sol.t)) <= 0.3 + 8eps(1.0)
        @test sol.u ≈ 2 .+ 1.3 .* sol.t .^ α ./ gamma(α + 1) rtol=3e-12

        # A zero startup indicator is explicitly supported, not divided by unchecked zero.
        uncapped = solve(constant_prob, constructor(α=α, ε=0.01))
        @test uncapped.t == [0.0, 1.0]
        @test uncapped.u[end] ≈ 2 + 1.3 / gamma(α + 1)

        empty_prob = CaputoODEProblem((u, p, t) -> -u, 2.0, α, 0.0)
        empty_sol = solve(empty_prob, constructor(α=α))
        @test empty_sol.t == [0.0]
        @test empty_sol.u == [2.0]

        # Parameters and the time/state scalar types are independent.
        complex_prob = CaputoODEProblem((u, p, t) -> p, 1 + im, Float32(0.5), 1, 2 - im)
        complex_sol = solve(complex_prob, constructor(α=0.5, ε=0.01, dtmax=0.3))
        @test complex_sol.u ≈ (1 + im) .+ (2 - im) .* complex_sol.t .^ 0.5 ./ gamma(1.5) rtol=3e-7
        vector_prob = CaputoODEProblem((u, p, t) -> p, [1.0, -2.0], α, 1.0, [2.0, 3.0])
        vector_sol = solve(vector_prob, constructor(α=α, ε=0.01, dtmax=0.3))
        @test vector_sol.u[end] ≈ [1.0, -2.0] + [2.0, 3.0] / gamma(α + 1) rtol=3e-12

        # Truncation of the integration interval must not be returned as a successful solve.
        @test_throws ErrorException solve(constant_prob, constructor(α=α, ε=0.01, dtmax=0.1, n_max=2))
        @test_throws ArgumentError solve(constant_prob, constructor(α=0.5))
        @test_throws ArgumentError constructor(α=α, ε=0.0)
        @test_throws ArgumentError constructor(α=α, dtmax=0.0)
        @test_throws ArgumentError constructor(α=α, n_max=0)
        @test_throws ErrorException solve(constant_prob,
            constructor(α=α, ε=1e-300, initial_indicator=1e300))
    end
end

@testset "Adaptive refinement versus an unproved tolerance guarantee" begin
    α = 0.6
    # Smooth time forcing has q0=0. Refining only epsilon cannot see it in AB1.
    linear_forcing = CaputoODEProblem((u, p, t) -> t, 0.0, α, 1.0)
    sol = solve(linear_forcing, ExplicitEulerAdaptative(α=α, ε=1e-10))
    @test sol.t == [0.0, 1.0]
    @test sol.u[end] == 0.0
    @test abs(sol.u[end] - 1 / gamma(α + 2)) > 0.1

    # A maximum step cap yields convergence even when the startup indicator vanishes.
    for (constructor, power, minimum_ratio) in
        ((ExplicitEulerAdaptative, 1, 1.7), (PredictorCorrectorAdaptative, 2, 3.0))
        prob = CaputoODEProblem((u, p, t) -> t^power, 1.0, α, 1.0)
        exact_power = t -> 1 + gamma(power + 1) / gamma(power + α + 1) * t^(power + α)
        errors = Float64[]
        for dtmax in (0.1, 0.05)
            sol = solve(prob, constructor(α=α, ε=0.5, dtmax=dtmax))
            @test sol.t[end] == 1.0
            push!(errors, maximum(abs.(sol.u .- exact_power.(sol.t))))
        end
        @test errors[2] < errors[1] / minimum_ratio
    end

    exact(t) = 1 - exp(t) * erfc(sqrt(t))
    prob = CaputoODEProblem((u, p, t) -> 1 - u, 0.0, 0.5, 1.0)
    for constructor in (ExplicitEulerAdaptative, PredictorCorrectorAdaptative)
        sol = solve(prob, constructor(α=0.5, ε=0.002, dtmax=0.02))
        @test maximum(abs.(sol.u .- exact.(sol.t))) < 0.01
        @test maximum(diff(sol.t)) > 2minimum(diff(sol.t))
    end
end

@testset "Adaptive indicator norm" begin
    α = 0.6
    scalar = CaputoODEProblem((u, p, t) -> 1 - u + 0.3 * sin(5t), 0.0, α, 2.0)
    vector = CaputoODEProblem((u, p, t) -> [1 - u[1], -2u[2] + cos(3t)], [0.0, 1.0], α, 2.0)
    one_component = CaputoODEProblem((u, p, t) -> [1 - u[1] + 0.3 * sin(5t)], [0.0], α, 2.0)
    for constructor in (ExplicitEulerAdaptative, PredictorCorrectorAdaptative)
        # The default is the Euclidean norm, which is |x| for a scalar state.
        @test constructor(α=α).norm === LinearAlgebra.norm
        for prob in (scalar, vector)
            reference = solve(prob, constructor(α=α, ε=0.01, dtmax=0.1))
            explicit = solve(prob, constructor(α=α, ε=0.01, dtmax=0.1, norm=LinearAlgebra.norm))
            @test (explicit.t, explicit.u) == (reference.t, reference.u)

            # Doubling a norm is the same as halving ε, including the estimated q0.
            doubled = solve(prob, constructor(α=α, ε=0.02, dtmax=0.1, norm=x -> 2 * norm(x)))
            halved = solve(prob, constructor(α=α, ε=0.01, dtmax=0.1))
            @test (doubled.t, doubled.u) == (halved.t, halved.u)
        end

        # A one-component vector measured by |x| reproduces the scalar solve.
        scalar_sol = solve(scalar, constructor(α=α, ε=0.01, dtmax=0.1))
        vector_sol = solve(one_component, constructor(α=α, ε=0.01, dtmax=0.1, norm=x -> abs(only(x))))
        @test vector_sol.t == scalar_sol.t
        @test only.(vector_sol.u) == scalar_sol.u

        # A norm that ignores the oscillating component takes fewer steps.
        everything = solve(vector, constructor(α=α, ε=0.01))
        first_only = solve(vector, constructor(α=α, ε=0.01, norm=x -> abs(x[1])))
        @test length(first_only.t) < length(everything.t)

        @test_throws DomainError solve(vector, constructor(α=α, ε=0.01, norm=x -> -1.0))
    end
end
