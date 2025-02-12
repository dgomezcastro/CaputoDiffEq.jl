using CaputoDiffEq
using Plots, LaTeXStrings, BenchmarkTools

struct BenchmarkDataSeries
    label::String
    times_elapsed::Vector{Float64}
    L∞_errors::Vector{Float64}
    dts::Union{Nothing,Vector{Float64}}
    function BenchmarkDataSeries(label, times_elapsed, L∞_errors, dts = nothing)
        new(label, times_elapsed, L∞_errors, dts)
    end
end


include("../test/reference_solutions/Caputo_linear_nonhomogeneous.jl")

α = 0.6
T = 1.0
f, u0, u_exact = exact_solution_Caputo_linear_nonhomogeneous(α)
global prob = CaputoODEProblem(f, u0, α, T)


εs = 2.0 .^ (-3:-1:-6)

times = Vector{Float64}(undef, length(εs))
errors = Vector{Float64}(undef, length(εs))
for (i, ε) in enumerate(εs)
    global alg = ExplicitEulerAdaptative(α = α, ε = ε)
    sol, times[i] = @btimed solve(prob, alg)
    errors[i] = maximum(abs.(sol.u - u_exact.(sol.t)))
end
adaptative_AB1 = BenchmarkDataSeries("AB1 adaptative", times, errors)

p1 = plot(
    εs,
    adaptative_AB1.L∞_errors,
    xaxis = :log,
    yaxis = :log,
    ylabel = "L∞ error",
    xlabel = "ε",
    label = adaptative_AB1.label,
    marker = :circle,
)

p2 = plot(
    adaptative_AB1.times_elapsed,
    adaptative_AB1.L∞_errors,
    xaxis = :log,
    yaxis = :log,
    ylabel = "L∞ error",
    xlabel = "time_elapsed",
    label = adaptative_AB1.label,
    marker = :circle,
)
plot(p1, p2)
