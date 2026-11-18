@testset "Positive exponential quadrature moments" begin
    # Integrating a known measure gives an independent check of both weights and rates.
    α = 0.7
    a, b, m = 0.3, 2.1, 3
    scale = inv(gamma(α) * gamma(1 - α))
    nodes, coefficients = CaputoDiffEq._gaussian_interval(a, b, x -> scale * x^(-α), m)
    @test all(a .< nodes .< b)
    @test all(coefficients .> 0)
    for k in 0:(2m - 1)
        exact = scale * (b^(k + 1 - α) - a^(k + 1 - α)) / (k + 1 - α)
        @test sum(coefficients .* nodes.^k) ≈ exact rtol=2e-10
    end

    bb = WeakLocalApproximationBB2023(α, 3, 3)
    c, rates = weights(bb)
    intervals = CaputoDiffEq.space_decomposition(bb)
    @test length(c) == 10
    @test all(c .> 0)
    @test rates[1] == 0.0
    @test all(rates[2:end] .> 0)
    @test sum(c) ≈ scale * intervals[end]^(1 - α) / (1 - α) rtol=2e-10
    @test all(kernel(bb, t) > 0 for t in (0.0, 0.01, 1.0, 10.0))
    @test_throws ArgumentError WeakLocalApproximationBB2023(0.5, 3, 3)
    @test_throws ArgumentError WeakLocalApproximationBB2023(1.0, 3, 3)
    @test_throws ArgumentError WeakLocalApproximationBB2023(α, 0, 3)
    @test_throws ArgumentError WeakLocalApproximationBB2023(α, 3, 0)

    for α in (0.2, 0.6, 0.9), r in (1.000001, 2.0)
        N = 7
        approximation = WeakLocalApproximationJaber2019(α, N, 1.0, r)
        c, rates = weights(approximation)
        @test length(c) == N
        @test all(c .> 0)
        @test all(rates .> 0)
        # expm1 avoids loss of significance for nearly coincident geometric nodes.
        lo = r^(-N / 2)
        measure_moment(k) = lo^(k + 1 - α) * expm1((k + 1 - α) * N * log(r)) /
            ((k + 1 - α) * gamma(α) * gamma(1 - α))
        @test sum(c) ≈ measure_moment(0) rtol=3e-13
        @test sum(c .* rates) ≈ measure_moment(1) rtol=3e-13
    end
    @test_throws ArgumentError WeakLocalApproximationJaber2019(0.0, 8, 1.0, 2.0)
    @test_throws ArgumentError WeakLocalApproximationJaber2019(0.6, 0, 1.0, 2.0)
    @test_throws ArgumentError WeakLocalApproximationJaber2019(0.6, 8, 0.0, 2.0)
    @test_throws ArgumentError WeakLocalApproximationJaber2019(0.6, 8, 1.0, 1.0)
end

@testset "Fractional-kernel convolution accuracy" begin
    # Preserve an end-to-end approximation check, while separating kernel error
    # from an ODE solver's error. Unit forcing has the exact fractional integral below.
    α = 0.6
    times = range(0.0, 1.0; length=65)
    exact = times .^ α ./ gamma(α + 1)
    refinements = ((WeakLocalApproximationBB2023(α, 3, 3), WeakLocalApproximationBB2023(α, 5, 5)),
                   (WeakLocalApproximationJaber2019(α, 20, 1.0), WeakLocalApproximationJaber2019(α, 40, 1.0)))
    for (coarse, fine) in refinements
        errors = Float64[]
        for approximation in (coarse, fine)
            c, rates = weights(approximation)
            integral(t) = sum(cn * (iszero(rate) ? t : -expm1(-rate * t) / rate)
                              for (cn, rate) in zip(c, rates))
            push!(errors, maximum(abs.(integral.(times) .- exact)))
        end
        # This is an accuracy target for these factor counts, not a bound for every N.
        # In particular, fitting a truncated L² criterion at N=20 does not enforce it.
        @test errors[2] < errors[1]
        @test errors[2] < 0.02
    end
end

@testset "Explicit kernel-error integration interval" begin
    # The default criterion excludes the singular origin; it is not the full L² norm.
    @test L2_distance_squared(t -> 2.0, t -> 0.0, 1.0) ≈
        4 * (1 - WEAK_MARKOVIAN_INTEGRATION_ϵ)
    @test L2_distance_squared(t -> 2.0, t -> 0.0, 1.0; lower_limit=0.0) ≈ 4.0
    @test L2_distance_squared(t -> 1 + 2im, t -> 0.0, 1.0; lower_limit=0.25) ≈ 3.75
    @test L2_distance_squared(t -> error("empty interval"), t -> 0.0, 1.0; lower_limit=1.0) == 0.0
    @test_throws ArgumentError L2_distance_squared(identity, identity, 1.0; lower_limit=-0.1)
end

using QuadGK: quadgk

# An independent integral in the time domain, including the singular origin.
# t=T*x^(1/(2α-1)) removes the leading squared-kernel singularity exactly.
function bb_full_l2_error(approximation; zero_weight_offset=0.0)
    α, T = approximation.α, approximation.T
    q = inv(2α - 1)
    power = q * (1 - α)
    leading = T^(α - 1) / gamma(α)
    return quadgk(0.0, 1.0; rtol=1e-10) do x
        remainder = leading - (kernel(approximation, T * x^q) + zero_weight_offset) * x^power
        T * q * remainder^2
    end[1]
end

function bb_integrated_kernel(approximation, t)
    c, rates = weights(approximation)
    return sum(cn * (iszero(rate) ? t : -expm1(-rate * t) / rate)
               for (cn, rate) in zip(c, rates))
end

@testset "Bayer–Breneis published practical prescription" begin
    # Bayer–Breneis (2023), Section 4.2: empirical constants and nearest-integer m.
    # https://www.wias-berlin.de/people/bayerc/files/breneis_21.pdf, p.18.
    for (α, target, expected_m, expected_n) in
        ((0.6, 16, 1, 16), (0.6, 32, 2, 16), (0.75, 16, 2, 8), (0.75, 64, 3, 21))
        approximation = WeakLocalApproximationBB2023(α, target; T=2.5)
        @test (approximation.m, approximation.n) == (expected_m, expected_n)
        @test length_of_basis(approximation) == expected_m * expected_n + 1
        H = α - 0.5
        A = sqrt(inv(H) + inv(1.5 - H))
        # Endpoints use the requested count, while rounding determines the actual count.
        expected_left = 0.65 / 2.5 * exp(3.1H - 1.8sqrt(target) / ((1.5 - H) * A))
        # The printed prefactor is exp(3 H^(-0.4)), with a nested superscript.
        # The authors' RoughKernel.py confirms it; PDF text extraction flattens it.
        expected_right = exp(3H^(-0.4) + 1.8sqrt(target) / (H * A)) / 2.5
        intervals = CaputoDiffEq.space_decomposition(approximation)
        @test first(intervals) ≈ expected_left rtol=3e-13
        @test last(intervals) ≈ expected_right rtol=3e-13
        @test all(diff(intervals) .> 0)
        @test maximum(diff(log.(intervals))) ≈ minimum(diff(log.(intervals))) rtol=2e-13
        if expected_m * expected_n == target
            specified = WeakLocalApproximationBB2023(α, expected_m, expected_n; T=2.5, rule=:practical)
            @test weights(approximation)[1] ≈ weights(specified)[1] rtol=2e-12
            @test weights(approximation)[2] ≈ weights(specified)[2] rtol=2e-12
        end
    end

    # Recorded before introducing the preset: the three-argument call retains
    # the original unit-horizon rule, including its historical mn+1 convention.
    sample_times = [0.001, 0.1, 1.0, 20.0]
    for (α, reference) in
        ((0.6, [9.740486057294925, 1.6333996273610298, 0.6993678316876712, 0.5641909445165432]),
         (0.75, [3.838611591976326, 1.4530706952530212, 0.8500981963132478, 0.6621887650294235]))
        legacy = WeakLocalApproximationBB2023(α, 3, 3)
        @test [kernel(legacy, t) for t in sample_times] ≈ reference rtol=2e-12
        @test !legacy.optimize_zero
        @test legacy.rule === :legacy
    end
end

@testset "Bayer–Breneis horizon scaling and optimized zero mode" begin
    for α in (0.6, 0.75), rule in (:legacy, :practical)
        unit = WeakLocalApproximationBB2023(α, 2, 8; rule)
        cunit, runit = weights(unit)
        for T in (0.1, 1.0, 20.0)
            approximation = WeakLocalApproximationBB2023(α, 2, 8; T, rule)
            c, rates = weights(approximation)
            @test c ≈ T^(α - 1) .* cunit rtol=3e-10
            @test rates ≈ runit ./ T rtol=3e-10
            @test all(isfinite, c) && all(c .>= 0)
            @test rates[1] == 0.0 && all(rates[2:end] .> 0)
            for fraction in (0.001, 0.25, 1.0)
                @test kernel(approximation, T * fraction) ≈
                    T^(α - 1) * kernel(unit, fraction) rtol=3e-10
            end
        end
    end

    for α in (0.6, 0.75), T in (0.1, 1.0, 20.0)
        optimized = WeakLocalApproximationBB2023(α, 16; T)
        ordinary = WeakLocalApproximationBB2023(α, 16; T, optimize_zero=false)
        @test bb_integrated_kernel(optimized, T) ≈ T^α / gamma(α + 1) rtol=2e-12
        @test weights(optimized)[2] ≈ weights(ordinary)[2] rtol=2e-13
        @test weights(optimized)[1][2:end] ≈ weights(ordinary)[1][2:end] rtol=2e-13

        # The L² objective is quadratic in the zero-mode weight. Independent
        # quadrature must find its minimum here, with curvature 2T.
        error = bb_full_l2_error(optimized)
        @test error <= bb_full_l2_error(ordinary) + 2e-11 * T^(2α - 1)
        δ = 0.1 * T^(α - 1)
        for offset in (-δ, δ)
            changed = bb_full_l2_error(optimized; zero_weight_offset=offset)
            @test changed - error ≈ T * δ^2 rtol=3e-7 atol=3e-10 * T^(2α - 1)
        end
    end
end

@testset "Bayer–Breneis practical accuracy and refinement" begin
    # Independent published values: Table 2, numerical-estimates column,
    # H=0.1 and T=1. The paper's N counts positive nodes, matching our API;
    # the authors' later Python API instead accepts a total count and subtracts one.
    # The tabulated values have six decimal places.
    for (target, published_error) in ((16, 0.098789), (64, 0.010345))
        approximation = WeakLocalApproximationBB2023(0.6, target; T=1.0)
        @test sqrt(bb_full_l2_error(approximation)) ≈ published_error atol=2e-6
    end
    for α in (0.6, 0.75), T in (0.1, 1.0, 20.0)
        coarse = WeakLocalApproximationBB2023(α, 16; T)
        fine = WeakLocalApproximationBB2023(α, 64; T)
        coarse_error, fine_error = sqrt(bb_full_l2_error(coarse)), sqrt(bb_full_l2_error(fine))
        norm_exact = T^(α - 0.5) / (gamma(α) * sqrt(2α - 1))
        @test fine_error < coarse_error / 2
        @test fine_error / norm_exact < 0.02
        times = T .* range(0.0, 1.0; length=129).^2
        exact = times .^ α ./ gamma(α + 1)
        error = maximum(abs.(bb_integrated_kernel.(Ref(fine), times) .- exact))
        @test error / (T^α / gamma(α + 1)) < 0.005
        # Cauchy–Schwarz bounds every integrated-kernel error by sqrt(T)||K-K_N||₂.
        @test error <= sqrt(T) * fine_error * (1 + 1e-9)
    end
end

@testset "Bayer–Breneis practical argument validation" begin
    for T in (0.0, -1.0, Inf, NaN)
        @test_throws ArgumentError WeakLocalApproximationBB2023(0.6, 16; T)
        @test_throws ArgumentError WeakLocalApproximationBB2023(0.6, 2, 8; T)
    end
    for α in (0.5, 1.0, NaN)
        @test_throws ArgumentError WeakLocalApproximationBB2023(α, 16)
    end
    @test_throws ArgumentError WeakLocalApproximationBB2023(0.6, 0)
    @test_throws ArgumentError WeakLocalApproximationBB2023(0.6, -1)
    @test_throws ArgumentError WeakLocalApproximationBB2023(0.6, 16; rule=:unknown)
    @test_throws ArgumentError WeakLocalApproximationBB2023(0.6, 2, 8; rule=:unknown)
    smallest = WeakLocalApproximationBB2023(0.6, 1)
    @test (smallest.m, smallest.n) == (1, 1)
    @test length_of_basis(smallest) == 2
    @test all(weights(smallest)[1] .>= 0)
end
