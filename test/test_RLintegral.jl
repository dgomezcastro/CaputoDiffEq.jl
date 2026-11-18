# Exact moments test the quadrature independently of the ODE implementation.
@testset "Riemann–Liouville product integration" begin
    grid = [0.0, 0.013, 0.18, 0.61, 1.0]
    for α in (0.2, 0.6, 0.9, 1.0)
        @testset "order $α" begin
            mass = 1 / gamma(α + 1)
            first_moment = 1 / gamma(α + 2)
            @test RLIntegral_generalized_piecewise_constant(α, 1.0, grid, fill(2.0, length(grid))) ≈ 2mass rtol=2e-13
            @test RLIntegral_generalized_piecewise_linear(α, 1.0, grid, 2 .+ 3grid) ≈ 2mass + 3first_moment rtol=2e-12
            @test RLIntegral_piecewise_linear(α, grid, complex.(2 .+ 3grid, 1 .- grid)) ≈
                  (2mass + 3first_moment) + im * (mass - first_moment) rtol=2e-12
            vectors = [[2 + 3t, 1 - t] for t in grid]
            @test RLIntegral_piecewise_linear(α, grid, vectors) ≈
                  [2mass + 3first_moment, mass - first_moment] rtol=2e-12

            # The first interval is a genuine integral, even with only two samples.
            T = 0.17
            @test RLIntegral_generalized_piecewise_linear(α, T, [0.0, T], [2.0, 2 + 3T]) ≈
                  2T^α / gamma(α + 1) + 3T^(α + 1) / gamma(α + 2) rtol=2e-12
            @test RLIntegral_generalized_piecewise_linear(α, T, [0.0], [2.0]) == 0.0
            @test RLIntegral_generalized_piecewise_constant(α, T, [0.0], [2 + im]) == 0im

            # Partial history, evaluated later than its last recorded point.
            T = 1.5
            partial_grid = [0.1, 0.12, 0.4, 0.7]
            lo, hi = first(partial_grid), last(partial_grid)
            partial_mass = ((T - lo)^α - (T - hi)^α) / gamma(α + 1)
            partial_first = T * partial_mass -
                α * ((T - lo)^(α + 1) - (T - hi)^(α + 1)) / gamma(α + 2)
            @test RLIntegral_generalized_piecewise_linear(α, T, partial_grid, 2 .+ 3partial_grid) ≈
                  2partial_mass + 3partial_first rtol=3e-12

            # dt does not divide T: the last sample represents the shortened cell.
            uniform = [0.0, 0.3, 0.6, 0.9, 1.0]
            @test RLIntegral_piecewise_linear_uniform_mesh(α, 1.0, 0.3, 2 .+ 3uniform) ≈
                  2mass + 3first_moment rtol=2e-12
            @test RLIntegral_piecewise_linear_of_function(α, 1.0, 0.3, t -> 2 + 3t) ≈
                  2mass + 3first_moment rtol=2e-12
            @test RLIntegral_piecewise_linear_uniform_mesh(α, 0.17, 0.3, [2.0, 2 + 3 * 0.17]) ≈
                  2 * 0.17^α / gamma(α + 1) + 3 * 0.17^(α + 1) / gamma(α + 2) rtol=2e-12
        end
    end

    # Smooth quadratic data have a second-order interpolation error.
    α = 0.6
    exact = gamma(3.0) / gamma(α + 3)
    errors = [abs(RLIntegral_piecewise_linear_of_function(α, 1.0, 1 / n, t -> t^2) - exact)
              for n in (16, 32)]
    @test errors[2] < errors[1] / 3.3

    @test_throws ArgumentError RLIntegral_generalized_piecewise_linear(0.6, 1.0, Float64[], Float64[])
    @test_throws ArgumentError RLIntegral_generalized_piecewise_linear(0.6, 1.0, [0.0, 0.0], [1.0, 1.0])
    @test_throws ArgumentError RLIntegral_generalized_piecewise_linear(0.6, 0.5, [0.0, 1.0], [1.0, 1.0])
    @test_throws ArgumentError RLIntegral_piecewise_linear_of_function(0.6, 1.0, 0.0, identity)
end
