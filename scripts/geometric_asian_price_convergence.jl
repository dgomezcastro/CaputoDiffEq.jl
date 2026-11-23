# Work and precision for one continuously monitored fixed-strike geometric Asian call.
include("geometric_asian.jl")
using Statistics

const MATURITY = 1.0
const STRIKE = 100.0

# Include the first moment in the work count. The real part of the weighted
# sum gives S0*M(1) - E[min(G_T,K)] before discounting.
function call_quadrature(order, cutoff)
    ispow2(cutoff) || error("Fourier cutoff must be a positive power of two")
    edges = [0; 2 .^ (0:trailing_zeros(cutoff))]
    arguments = ComplexF64[1]
    weights = ComplexF64[ASIAN.spot]
    k = log(STRIKE / ASIAN.spot)
    for (lo,hi) in zip(edges, Iterators.drop(edges, 1))
        nodes, gauss_weights = gauss(order, lo, hi)
        append!(arguments, 0.5 .+ im .* nodes)
        for (v,weight) in zip(nodes, gauss_weights)
            push!(weights, -sqrt(ASIAN.spot * STRIKE) * weight * cis(-v*k) / (pi * (0.25 + v^2)))
        end
    end
    return [(; zeta, weight, prob=asian_problem(MATURITY, zeta)) for (zeta,weight) in zip(arguments, weights)]
end

function call_value(plan, algorithm)
    total_steps, min_steps, max_steps = 0, typemax(Int), 0
    payoff = 0.0
    for (zeta,weight,prob) in plan
        sol = solve(prob, algorithm(zeta))
        @assert last(sol.t) == MATURITY
        moment = asian_moment(prob, sol, zeta)
        payoff += real(weight * moment)
        steps = length(sol.t) - 1
        total_steps += steps
        min_steps = min(min_steps, steps)
        max_steps = max(max_steps, steps)
    end
    call = exp(-ASIAN.rate * MATURITY) * payoff
    @assert isfinite(call) && call > 0
    return (; call, total_steps, min_steps, max_steps)
end

function price_reference(dir)
    checks = NamedTuple[]
    for (n,order,cutoff) in ((512,12,32), (512,12,64), (512,20,64),
                             (4096,16,64), (8192,16,64), (8192,20,128))
        plan = call_quadrature(order, cutoff)
        alg = PredictorCorrector(MATURITY/n)
        value = call_value(plan, _ -> alg)
        push!(checks, (; T=MATURITY, K=STRIKE, steps=n, order, cutoff, transforms=length(plan), value.call))
    end
    write_asian_csv(dir, "price-reference.csv", checks)
    return last(checks).call
end

function measure_price!(rows, method, setting, algorithm, plan, reference, order, cutoff)
    value = call_value(plan, algorithm)
    times = Float64[]
    for _ in 1:3
        GC.gc()
        push!(times, @elapsed call_value(plan, algorithm))
    end
    push!(rows, (; problem="asian", T=MATURITY, K=STRIKE, spot=ASIAN.spot, rate=ASIAN.rate,
                 v0=ASIAN.v0, theta=ASIAN.theta, alpha=ASIAN.alpha, kappa=ASIAN.kappa,
                 nu=ASIAN.nu, rho=ASIAN.rho, method, setting, order, cutoff, transforms=length(plan),
                 value..., reference, price_error=abs(value.call-reference), median_seconds=median(times)))
end

function price_convergence(dir)
    mkpath(dir)
    reference = price_reference(dir)
    order, cutoff = 12, 32
    plan = call_quadrature(order, cutoff)
    rows = NamedTuple[]
    for (scheme, fixed, adaptive, power) in (("AB1", ExplicitEuler, ExplicitEulerAdaptive, 1/ASIAN.alpha),
                                              ("PC", PredictorCorrector, PredictorCorrectorAdaptive, (1+ASIAN.alpha)/ASIAN.alpha))
        for n in (32,64,128,256)
            for (mesh, grid) in (("uniform", MATURITY/n), ("graded", MATURITY .* ((0:n)./n).^power))
                alg = fixed(grid)
                measure_price!(rows, scheme*" "*mesh, n, _ -> alg, plan, reference, order, cutoff)
            end
        end
        for k in 3:7
            delta = 2.0^-k
            algorithm(zeta) = adaptive(; α=ASIAN.alpha, ε=delta*(1+abs(zeta)), dtmax=MATURITY*sqrt(delta)/4,
                                        n_max=10_000, initial_indicator=0.0)
            measure_price!(rows, scheme*" adaptive", delta, algorithm, plan, reference, order, cutoff)
        end
    end
    for target in (21,255)
        kernel = WeakLocalApproximationBB2023(ASIAN.alpha, target; T=MATURITY, rule=:practical)
        method = "Weak-Markovian " * string(length_of_basis(kernel))
        for n in (32,64,128,256)
            alg = WeakLocal(kernel, CaputoDiffEq.IMEXEuler(MATURITY/n))
            measure_price!(rows, method, n, _ -> alg, plan, reference, order, cutoff)
        end
    end
    write_asian_csv(dir, "price-convergence.csv", rows)
end

if abspath(PROGRAM_FILE) == @__FILE__
    dir = isempty(ARGS) ? joinpath(get(ENV, "CAPUTO_RESULTS_DIR", joinpath(pwd(), "paper-results")), "geometric-asian") : only(ARGS)
    price_convergence(dir)
end
