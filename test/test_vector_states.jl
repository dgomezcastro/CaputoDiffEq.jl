@testset "Stacked scalar equations share one history pass" begin
    # Five independent complex Riccati equations, solved separately and as one
    # vector problem. Each component must reproduce its scalar solve exactly.
    α, T = 0.75, 1.3
    a = [complex(-0.3, 0.2j) for j in 0:4]
    b = [complex(-1.15, 0.1j) for j in 0:4]
    scalar_rhs(u, p, t) = (p.a * t)^2 - p.a * t + p.b * u + (p.c * u)^2 / 2
    vector_rhs(u, p, t) = @. (p.a * t)^2 - p.a * t + p.b * u + (p.c * u)^2 / 2
    scalar_problem(j) = CaputoODEProblem(scalar_rhs, 0.0im, α, T, (a = a[j], b = b[j], c = 0.39))
    stacked = CaputoODEProblem(vector_rhs, zeros(ComplexF64, 5), α, T, (; a, b, c = 0.39))
    grid = T .* ((0:40) ./ 40) .^ (7 / 3)
    for alg in (ExplicitEuler(T / 37), PredictorCorrector(T / 37), PredictorCorrector(0.031),
                ExplicitEuler(grid), PredictorCorrector(grid))
        vector_sol = solve(stacked, alg)
        for j in eachindex(a)
            scalar_sol = solve(scalar_problem(j), alg)
            @test vector_sol.t == scalar_sol.t
            @test getindex.(vector_sol.u, j) == scalar_sol.u
        end
    end

    # An adaptive solve equals the prescribed solve on the mesh it generated.
    for (adaptive, fixed) in ((ExplicitEulerAdaptive, ExplicitEuler),
                              (PredictorCorrectorAdaptive, PredictorCorrector))
        sol = solve(stacked, adaptive(; α, ε = 0.01, dtmax = 0.05))
        @test sol.u == solve(stacked, fixed(sol.t)).u
    end

    # The history update must not allocate a new state per history cell.
    alg = PredictorCorrector(T .* ((0:200) ./ 200) .^ 2)
    longer = PredictorCorrector(T .* ((0:400) ./ 400) .^ 2)
    solve(stacked, alg)
    solve(stacked, longer)
    @test @allocated(solve(stacked, longer)) < 3 * @allocated(solve(stacked, alg))

    # The same holds for the factor updates of a finite exponential kernel.
    kernel = WeakLocalApproximationBB2023(α, 21; T, rule = :practical)
    for dt in (T / 64, T / 61.5)
        alg = WeakLocal(kernel, CaputoDiffEq.IMEXEuler(dt))
        vector_sol = solve(stacked, alg)
        for j in eachindex(a)
            @test getindex.(vector_sol.u, j) == solve(scalar_problem(j), alg).u
        end
    end
end
