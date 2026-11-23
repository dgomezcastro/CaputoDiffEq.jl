# julia --project=. scripts/forced_relaxation.jl /path/to/Overleaf/figures/reproducibility
using CaputoDiffEq, QuadGK, SpecialFunctions, Statistics

const T = 20.0
const ALPHA = 0.5
const INITIAL_LOAD = exp(-T)

forcing(u, p, t) = exp(t - T) - u
exact(t) = exp(t - T) * erf(sqrt(t)) / 2 + INITIAL_LOAD * (sqrt(t / pi) - t * erfcx(sqrt(t)))

# k is the inverse Laplace transform of 1/(sqrt(s)+1). The exponential load
# gives u' = u + exp(-T)*k and k' = k - 1/(2*sqrt(pi)*t^(3/2)).
relaxation_kernel(t) = inv(sqrt(pi * t)) - erfcx(sqrt(t))
velocity(t) = iszero(t) ? Inf : exact(t) + INITIAL_LOAD * relaxation_kernel(t)
function acceleration(t)
    iszero(t) && return -Inf
    return exact(t) + INITIAL_LOAD * (2 * relaxation_kernel(t) - 1 / (2 * sqrt(pi) * t^(3/2)))
end

function bisect(f, left, right)
    left_negative = signbit(f(left))
    @assert left_negative != signbit(f(right))
    for _ in 1:65
        mid = (left + right) / 2
        (mid == left || mid == right) && break
        if signbit(f(mid)) == left_negative
            left = mid
        else
            right = mid
        end
    end
    return (left + right) / 2
end

# k(t) = integral_0^infty exp(-xt)*sqrt(x)/(pi*(1+x)) dx, hence k'' > 0.
# (exp(-t)*u'')' = exp(-T-t)*k'' > 0. Split at the unique inflection so
# the exact slope is monotone on each segment of a cell.
function trajectory_error(sol, inflection)
    nodal_errors = abs.(sol.u .- exact.(sol.t))
    nodal, index = findmax(nodal_errors)
    peak, peak_time = nodal, sol.t[index]
    for i in 1:length(sol.t)-1
        left, right = sol.t[i], sol.t[i + 1]
        slope = (sol.u[i + 1] - sol.u[i]) / (right - left)
        slope_difference(t) = velocity(t) - slope
        cuts = left < inflection < right ? (left, inflection, right) : (left, right)
        for j in 1:length(cuts)-1
            a, b = cuts[j], cuts[j + 1]
            if signbit(slope_difference(a)) != signbit(slope_difference(b))
                t = bisect(slope_difference, a, b)
                err = abs(sol.u[i] + slope * (t - left) - exact(t))
                if err > peak
                    peak, peak_time = err, t
                end
            end
        end
    end
    return (; nodal, trajectory=peak, peak_time, terminal=last(nodal_errors))
end

function solve_and_record(io, prob, alg, scale, mesh, r, inflection; expected_steps=nothing)
    sol = solve(prob, alg)
    n = length(sol.t) - 1
    @assert last(sol.t) == T && (isnothing(expected_steps) || n == expected_steps)
    errors = trajectory_error(sol, inflection)
    times = Float64[]
    for _ in 1:5
        GC.gc()
        push!(times, @elapsed solve(prob, alg))
    end
    steps = diff(sol.t)
    late = count(>=(T - 2), sol.t[1:end-1])
    println(io, join((scale, mesh, r, n, late, minimum(steps), maximum(steps),
                      values(errors)..., 1000 * median(times)), ','))
    return n
end

function experiment(dir)
    # Independently integrate the convolution after the substitution s = x^2.
    for t in (0.001, 0.1, 1.0, 10.0, 18.0, T)
        integral, _ = quadgk(x -> 2 * (exp(-x^2) / sqrt(pi) - x * erfc(x)), 0.0, sqrt(t); rtol=2e-14)
        @assert isapprox(exp(t - T) * integral, exact(t); rtol=2e-13)
    end
    prob = CaputoODEProblem(forcing, 0.0, ALPHA, T)
    inflection = bisect(acceleration, 0.0, T)
    mkpath(dir)
    open(joinpath(dir, "forced-relaxation.csv"), "w") do io
        println(io, "epsilon,mesh,r,steps,steps_starting_at_or_after_18,hmin,hmax,nodal,trajectory,peak_time,terminal,solve_ms")
        for k in 4:10
            scale = 2.0^-k
            adaptive = PredictorCorrectorAdaptive(; α=ALPHA, ε=scale, dtmax=sqrt(scale),
                                                   n_max=200_000, initial_indicator=INITIAL_LOAD / gamma(1 + ALPHA))
            n = solve_and_record(io, prob, adaptive, scale, "adaptive", "", inflection)
            # The scalar step enables the package's uniform-weight cache. Allow
            # for rounding in n*h so a spurious short interval cannot be appended.
            h = T / n
            uniform = PredictorCorrector(n * h < T ? nextfloat(h) : h)
            solve_and_record(io, prob, uniform, scale, "uniform", 1.0, inflection; expected_steps=n)
            x = collect(0:n) ./ n
            for side in (:left, :right)
                powers = if k == 8
                    (1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
                elseif side == :left
                    (1.5, 3.0)
                else
                    (3.0,)
                end
                for r in powers
                    left_nodes = T .* x.^r
                    nodes = side == :left ? left_nodes : reverse(T .- left_nodes)
                    name = side == :left ? "graded" : "right-graded"
                    solve_and_record(io, prob, PredictorCorrector(nodes), scale, name, r,
                                     inflection; expected_steps=n)
                end
            end
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    experiment(isempty(ARGS) ? get(ENV, "CAPUTO_RESULTS_DIR", joinpath(pwd(), "paper-results")) : only(ARGS))
end
