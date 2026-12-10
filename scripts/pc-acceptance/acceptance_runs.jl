# Runs of the PC acceptance test (Table 3). From the package checkout:
#   julia --project=. scripts/pc-acceptance/acceptance_runs.jl > pc-acceptance.csv
# The archived environment can also be used with the checkout as argument.
using SpecialFunctions, MittagLeffler, Printf

solver_dir = isempty(ARGS) ? dirname(Base.active_project()) : only(ARGS)
weights = joinpath(solver_dir, "src", "integral", "RLIntegral.jl")
isfile(weights) || error("Supply the reviewed CaputoDiffEq checkout as the script argument")
include(weights)
include(joinpath(@__DIR__, "exact_audit.jl"))

# Scalar verification of the PC acceptance rule. The bound is evaluated
# in Float64. Comparisons below measure discretisation error.
function checked_pc(f, u0, alpha, T, tolerance, Lu, Lt)
    invgamma1 = inv(gamma(1 + alpha))
    invgamma2 = inv(gamma(2 + alpha))
    gain = T^alpha * invgamma1 * real(mittleff(alpha, Lu * T^alpha))
    defect_limit = tolerance / (2 * (1 + gain * Lu))
    t = [0.0]
    u = [u0]
    g = [f(u0, 0.0)]
    slopes = Float64[]
    magnitude = abs(g[1])
    last_variation = 0.0
    last_defect = 0.0
    max_defect = max_forcing_defect = 0.0
    rejected = 0
    h = T

    while t[end] < T
        target = min(t[end] + h, T)
        h = target - t[end]
        h > 0 || error("Time step underflow")
        predictor = corrector = u0
        variation = abs(g[1]) * target^alpha * invgamma1
        for j in eachindex(slopes)
            left, right = _rl_cell_weights(alpha, target, t[j], t[j + 1], invgamma1)
            predictor += (left + right) * g[j]
            corrector += left * g[j] + right * g[j + 1]
            variation += slopes[j] * _rl_mass(alpha + 1, target, t[j], t[j + 1], invgamma2)
        end
        left, right = _rl_cell_weights(alpha, target, t[end], target, invgamma1)
        predictor += (left + right) * g[end]
        predicted_rhs = f(predictor, target)
        corrector += left * g[end] + right * predicted_rhs
        new_rhs = f(corrector, target)
        defect = right * abs(new_rhs - predicted_rhs)
        slope = abs(new_rhs - g[end]) / h
        variation += slope * h^(alpha + 1) * invgamma2
        trial_magnitude = max(magnitude, abs(new_rhs))
        holder = 2 * trial_magnitude * (h/2)^alpha * invgamma1
        H = Lu * min(max(variation - last_variation, 0.0), holder) + Lt * h/2

        if defect <= defect_limit && gain * H <= tolerance/2
            push!(t, target)
            push!(u, corrector)
            push!(g, new_rhs)
            push!(slopes, slope)
            max_defect = max(max_defect, defect)
            max_forcing_defect = max(max_forcing_defect, H + Lu * max(defect, last_defect))
            magnitude, last_variation, last_defect = trial_magnitude, variation, defect
            if defect <= defect_limit/2 && gain * H <= tolerance/4
                h *= 2
            end
            h = min(h, T - target)
        else
            rejected += 1
            h /= 2
        end
    end
    return (; t, u, g, rejected, bound=max_defect + gain * max_forcing_defect)
end

function check_case(name, f, reference, alpha, T, Lu, Lt, tolerance)
    sol = checked_pc(f, 0.0, alpha, T, tolerance, Lu, Lt)
    nodal = maximum(abs.(sol.u - reference.(sol.t)))
    # Sample the theorem's continuous convolution reconstruction at midpoints.
    midpoint = 0.0
    for i in 1:(length(sol.t) - 1)
        tmid = (sol.t[i] + sol.t[i+1]) / 2
        gmid = (sol.g[i] + sol.g[i+1]) / 2
        times = vcat(view(sol.t, 1:i), tmid)
        forcing = vcat(view(sol.g, 1:i), gmid)
        value = sol.u[1] + RLIntegral_piecewise_linear(alpha, times, forcing)
        midpoint = max(midpoint, abs(value - reference(tmid)))
    end
    @assert last(sol.t) == T
    @assert max(nodal, midpoint) <= sol.bound + 1e-13
    @assert sol.bound <= tolerance + 1e-13
    audited = audit_pc_trajectory(sol, f, Int(Lu), Int(Lt))
    # The tolerances in the table are the exact decimals 1/10, 1/20, 1/40.
    target = 1 // round(Int, inv(tolerance))
    @assert audited < target
    # Print a guaranteed upper bound rounded *up* to the next 1e-7.
    ceiling7 = ceil(BigInt, audited * 10^7) // big(10)^7
    @printf("%s,%.3g,%d,%d,%.8e,%.8e,%.8e,%.7f\n",
            name, tolerance, length(sol.t) - 1, sol.rejected, sol.bound, nodal, midpoint, Float64(ceiling7))
end

alpha, T = 0.6, 1.0
println("problem,tolerance,accepted,rejected,bound,nodal_error,midpoint_error,audited_bound")
for tolerance in (0.1, 0.05, 0.025)
    check_case("linear", (u, t) -> 1-u, t -> 1-real(mittleff(alpha, -t^alpha)),
               alpha, T, 1.0, 0.0, tolerance)
    check_case("quadratic_forcing", (u, t) -> t^2, t -> 2t^(2 + alpha)/gamma(3 + alpha),
               alpha, T, 0.0, 2T, tolerance)
end
