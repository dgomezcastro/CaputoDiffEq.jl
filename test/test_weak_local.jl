# Fixed, known kernel: this separates ODE discretisation error from kernel-fitting error.
struct TestExponentialKernel <: CaputoDiffEq.WeakLocalApproximation
    α::Float64
    c::Vector{Float64}
    λ::Vector{Float64}
end
CaputoDiffEq.weights(kernel::TestExponentialKernel) = (kernel.c, kernel.λ)

@testset "Exponential-kernel ODE representation" begin
    α = 0.6
    kernel = TestExponentialKernel(α, [0.4, 0.6], [0.7, 2.0])
    moment0(t) = sum(c * (-expm1(-λ * t)) / λ for (c, λ) in zip(kernel.c, kernel.λ))
    moment1(t) = sum(c * (t / λ + expm1(-λ * t) / λ^2) for (c, λ) in zip(kernel.c, kernel.λ))

    # f depends explicitly on t and p; passing the time grid or dropping p must fail this test.
    prob = CaputoODEProblem((u, p, t) -> p * t, 2.0, α, 1.0, 1.3)
    exact(t) = 2 + 1.3moment1(t)
    errors = Float64[]
    for n in (64, 128)
        sol = solve(prob, WeakLocal(kernel, CaputoDiffEq.IMEXEuler(1 / n)))
        @test sol.u[1] == 2.0
        @test sol.t[end] == 1.0
        push!(errors, maximum(abs.(sol.u .- exact.(sol.t))))
    end
    @test errors[2] < errors[1] / 1.8
    @test errors[2] < 0.005
    accurate = solve(prob, WeakLocal(kernel, OrdinaryDiffEq.Tsit5()))
    @test maximum(abs.(accurate.u .- exact.(accurate.t))) < 2e-7

    for ode_alg in (CaputoDiffEq.IMEXEuler(0.3), OrdinaryDiffEq.Tsit5())
        # The constant initial state must not decay with the exponential factors.
        stationary = CaputoODEProblem((u, p, t) -> zero(u), 2 + im, α, 1.0)
        stationary_sol = solve(stationary, WeakLocal(kernel, ode_alg))
        @test all(u -> isapprox(u, 2 + im; atol=1e-12), stationary_sol.u)
        @test stationary_sol.t[end] == 1.0

        empty = solve(CaputoODEProblem((u, p, t) -> -u, 2.0, α, 0.0), WeakLocal(kernel, ode_alg))
        @test empty.t == [0.0]
        @test empty.u == [2.0]
    end

    complex_prob = CaputoODEProblem((u, p, t) -> p, 1 + 2im, α, 1.0, 2 - im)
    complex_sol = solve(complex_prob, WeakLocal(kernel, OrdinaryDiffEq.Tsit5()))
    @test maximum(abs.(complex_sol.u .- ((1 + 2im) .+ (2 - im) .* moment0.(complex_sol.t)))) < 3e-7

    vector_prob = CaputoODEProblem((u, p, t) -> p, [1.0, -2.0], α, 1.0, [2.0, 3.0])
    vector_sol = solve(vector_prob, WeakLocal(kernel, OrdinaryDiffEq.Tsit5()))
    @test all(norm(u - ([1.0, -2.0] + moment0(t) * [2.0, 3.0])) < 5e-7
              for (u, t) in zip(vector_sol.u, vector_sol.t))
    vector_imex = solve(vector_prob, WeakLocal(kernel, CaputoDiffEq.IMEXEuler(1 / 128)))
    @test norm(vector_imex.u[end] - ([1.0, -2.0] + moment0(1.0) * [2.0, 3.0])) < 0.01

    # Neither a zero weight nor a non-decaying mode changes the initial-state convention.
    zero_modes = TestExponentialKernel(α, [0.0, 0.3, 0.7], [10.0, 0.0, 2.0])
    constant = CaputoODEProblem((u, p, t) -> p, 2.0, α, 1.0, 1.3)
    zero_mode_sol = solve(constant, WeakLocal(zero_modes, OrdinaryDiffEq.Tsit5()))
    @test abs(zero_mode_sol.u[end] - (2 + 1.3 * (0.3 + 0.7 * (-expm1(-2.0)) / 2))) < 2e-7

    shortened = solve(prob, WeakLocal(kernel, CaputoDiffEq.IMEXEuler(0.3)))
    @test shortened.t == [0.0, 0.3, 0.6, 0.9, 1.0] ||
          shortened.t ≈ [0.0, 0.3, 0.6, 0.9, 1.0]
    @test all(diff(shortened.t) .> 0)
    @test_throws ArgumentError solve(prob, WeakLocal(TestExponentialKernel(0.5, [1.0], [1.0]), CaputoDiffEq.IMEXEuler(0.1)))
end
