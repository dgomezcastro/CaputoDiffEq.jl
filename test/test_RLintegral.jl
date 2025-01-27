using CaputoDiffEq

## Uncomment for debugging
# include("../src/integral/RLIntegral.jl")

using SpecialFunctions, Test, Plots, LaTeXStrings

@testset "RL Integral" begin
    α = 0.6
    T = 1.0
    p = 2.0
    u(t) = t^p

    I = T^(p + α) * gamma(p + 1) / gamma(α + p + 1)

    dt = 1e-4
    t = [0:dt:T;]
    I1 = RLIntegral_generalized_piecewise_constant(α, T, t, u.(t))
    I2 = RLIntegral_piecewise_linear_uniform_mesh(α, T, t[2] - t[1], u.(t))
    I3 = RLIntegral_piecewise_linear_of_function(α, T, dt, u)
    @test I1 ≈ I atol = 1e-5
    @test I2 ≈ I atol = 1e-7
    @test I3 ≈ I atol = 1e-7
end

## Represent convergence graph
# dts = 2.0 .^ [-6.0:-1:-15.0;]
# errors_constant = zeros(length(dts))
# errors_linear = zeros(length(dts))
# for (i, dt) in enumerate(dts)
#     t = [0:dt:T;]
#     U = u.(t)
#     I1 = RLIntegral_generalized_piecewise_constant(α, T, t, U)
#     # I2 = RLIntegral_piecewise_linear_of_function(α, T, dt, u)
#     I2 = RLIntegral_piecewise_linear_uniform_mesh(α, T, dt, U)
#     errors_constant[i] = abs(I1 - I)
#     errors_linear[i] = abs(I2 - I)
# end

# plot(dts, errors_constant, label = "Piece-wise constant", marker = :circle)
# plot!(dts, errors_linear, label = "Piece-wise linear", marker = :circle)
# plot!(
#     title = latexstring(
#         "Approximation of \$I_{\\alpha} f (1.0), \\alpha=$α, f(t) = t^{$p}\$",
#     ),
#     xaxis = :log,
#     yaxis = :log,
#     xlabel = L"dt",
#     ylabel = "error",
#     legend = :bottomright,
# )