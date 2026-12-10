# Padé reference for the European Riccati equation at T=20, and a check of the
# saved graded PC reference trajectories against it:
#   CAPUTO_RESULTS_DIR=RESULTS julia --project=. scripts/shared/european_riccati_pade.jl
using LinearAlgebra
using Printf
using SpecialFunctions

# Coefficients in ascending powers of z = t^alpha for the paper's Riccati equation.
function riccati_coefficients(degree)
    alpha = BigFloat(3) / 4
    nu = parse(BigFloat, "0.39")
    constant = complex(-one(alpha), -one(alpha)) / 2
    linear = complex(parse(BigFloat, "-1.15"), parse(BigFloat, "-0.64") * nu)
    quadratic = nu^2 / 2
    d = zeros(typeof(linear), degree + 1)
    d[2] = constant / gamma(1 + alpha)
    for k in 1:(degree - 1)
        convolution = sum((d[j + 1] * d[k - j + 1] for j in 1:(k - 1)); init=zero(linear))
        ratio = gamma(1 + k * alpha) / gamma(1 + (k + 1) * alpha)
        d[k + 2] = ratio * (linear * d[k + 1] + quadratic * convolution)
    end
    return d
end

# Q(0) = 1 and Q(z)u(z) - P(z) vanishes through degree 2m.
function diagonal_pade(d, m)
    matrix = [d[m + i - j + 1] for i in 1:m, j in 1:m]
    q = vcat(one(eltype(d)), matrix \ (-d[(m + 2):(2m + 1)]))
    p = [sum(q[j + 1] * d[i - j + 1] for j in 0:i) for i in 0:m]
    return (; p, q)
end

evaluate(pade, z) = evalpoly(z, pade.p) / evalpoly(z, pade.q)

function reference_nodes(path)
    times = Float64[]
    values = ComplexF64[]
    for line in Iterators.drop(eachline(path), 1)
        t, re, im = parse.(Float64, split(line, ','))
        push!(times, t)
        push!(values, complex(re, im))
    end
    return times, values
end

# On [left,right], |Q(y)-Q(left)| <= (right-left) sum j |q_j| right^(j-1).
function minimum_denominator_bound(q, horizon, alpha)
    grid = range(zero(alpha), BigFloat(horizon)^alpha, length=1025)
    derivative_majorant = [j * abs(q[j + 1]) for j in 1:(length(q) - 1)]
    return minimum(abs(evalpoly(left, q)) - (right - left) * evalpoly(right, derivative_majorant)
                   for (left, right) in zip(grid, Iterators.drop(grid, 1)))
end

# Evaluate the archived reference using the reconstruction in european-reference/reference_trajectories.jl.
function comparison_grid_error(times, values, pade, alpha)
    leading = (-0.5 - 0.5im) / gamma(1.75)
    remainder = values .- leading .* times .^ 0.75
    discrepancy = zero(alpha)
    for t in range(first(times), last(times), length=1025)
        ref = if t == first(times)
            first(values)
        elseif t == last(times)
            last(values)
        else
            j = searchsortedlast(times, t)
            theta = (t - times[j]) / (times[j + 1] - times[j])
            (1 - theta) * remainder[j] + theta * remainder[j + 1] + leading * t^0.75
        end
        discrepancy = max(discrepancy, abs(evaluate(pade, BigFloat(t)^alpha) - ref))
    end
    return discrepancy
end

function main()
    lower_precision = setprecision(512) do
        diagonal_pade(riccati_coefficients(80), 40)
    end
    setprecision(1024) do
        alpha = BigFloat(3) / 4
        d = riccati_coefficients(96)
        for horizon in ("0.1", "1")
            path = joinpath(get(ENV, "CAPUTO_RESULTS_DIR", joinpath(pwd(), "paper-results")), "short-horizon-benchmarks", "T" * horizon, "reference-finance.csv")
            times, reference = reference_nodes(path)
            z = BigFloat.(times) .^ alpha
            series = evalpoly.(z, Ref(d))
            shorter = evalpoly.(z, Ref(d[1:49]))
            @printf("T=%s  nodes=%d  PC/series=%.5e  degree 48/96=%.5e\n",
                    horizon, length(z), maximum(abs.(series - reference)), maximum(abs.(series - shorter)))
        end
        times, reference = reference_nodes(joinpath(get(ENV, "CAPUTO_RESULTS_DIR", joinpath(pwd(), "paper-results")), "reference-finance.csv"))
        z = BigFloat.(times) .^ alpha
        previous = nothing
        for m in (24, 32, 40)
            pade = diagonal_pade(d, m)
            values = evaluate.(Ref(pade), z)
            @printf("T=20  nodes=%d  m=%d  PC/Pade=%.5e  denominator bound=%.5g\n",
                    length(z), m, maximum(abs.(values - reference)),
                    minimum_denominator_bound(pade.q, 20, alpha))
            if !isnothing(previous)
                @printf("  successive orders=%.5e\n", maximum(abs.(values - previous)))
            end
            if m == 40
                alternate = evaluate.(Ref(lower_precision), z)
                @printf("  512/1024-bit coefficient solves=%.5e\n", maximum(abs.(values - alternate)))
                @printf("  1025 uniform comparison nodes=%.5e\n",
                        comparison_grid_error(times, reference, pade, alpha))
            end
            previous = values
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
