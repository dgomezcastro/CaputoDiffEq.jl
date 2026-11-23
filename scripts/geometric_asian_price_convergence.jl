# Work and precision for one continuously monitored fixed-strike geometric Asian call.
include("geometric_asian.jl")
using Statistics

const MATURITY = 1.0
const STRIKE = 100.0
const ASIAN_CALL = (; name="asian", problem=asian_problem, moment=asian_moment,
                    known_forward=false, startup=w -> 0.0)

# The Asian forward needs a first-moment solve. For the European call the
# forward is known, so only contour solves enter its interval count.
function call_quadrature(order, cutoff, contract=ASIAN_CALL; model=ASIAN)
    ispow2(cutoff) || error("Fourier cutoff must be a positive power of two")
    edges = [0; 2 .^ (0:trailing_zeros(cutoff))]
    arguments = contract.known_forward ? ComplexF64[] : ComplexF64[1]
    weights = contract.known_forward ? ComplexF64[] : ComplexF64[model.spot]
    k = log(STRIKE / model.spot)
    for (lo,hi) in zip(edges, Iterators.drop(edges, 1))
        nodes, gauss_weights = gauss(order, lo, hi)
        append!(arguments, 0.5 .+ im .* nodes)
        for (v,weight) in zip(nodes, gauss_weights)
            push!(weights, -sqrt(model.spot * STRIKE) * weight * cis(-v*k) / (pi * (0.25 + v^2)))
        end
    end
    samples = [(; zeta, weight, prob=contract.problem(MATURITY, zeta, model))
               for (zeta,weight) in zip(arguments, weights)]
    forward = contract.known_forward ? model.spot * exp(model.rate * MATURITY) : 0.0
    return (; samples, forward, discount=exp(-model.rate*MATURITY), contract)
end

function call_value(plan, algorithm)
    total_steps, min_steps, max_steps = 0, typemax(Int), 0
    payoff = plan.forward
    for (zeta,weight,prob) in plan.samples
        sol = solve(prob, algorithm(zeta))
        @assert last(sol.t) == MATURITY
        moment = plan.contract.moment(prob, sol, zeta)
        payoff += real(weight * moment)
        steps = length(sol.t) - 1
        total_steps += steps
        min_steps = min(min_steps, steps)
        max_steps = max(max_steps, steps)
    end
    call = plan.discount * payoff
    @assert isfinite(call) && call > 0
    return (; call, total_steps, min_steps, max_steps)
end

function price_reference(dir, contract=ASIAN_CALL)
    checks = NamedTuple[]
    for (n,order,cutoff) in ((512,12,32), (512,12,64), (512,20,64),
                             (4096,16,64), (8192,16,64), (8192,20,128))
        plan = call_quadrature(order, cutoff, contract)
        alg = PredictorCorrector(MATURITY/n)
        value = call_value(plan, _ -> alg)
        push!(checks, (; T=MATURITY, K=STRIKE, steps=n, order, cutoff, transforms=length(plan.samples), value.call))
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
    push!(rows, (; problem=plan.contract.name, T=MATURITY, K=STRIKE, spot=ASIAN.spot, rate=ASIAN.rate,
                 v0=ASIAN.v0, theta=ASIAN.theta, alpha=ASIAN.alpha, kappa=ASIAN.kappa,
                 nu=ASIAN.nu, rho=ASIAN.rho, method, setting, order, cutoff, transforms=length(plan.samples),
                 value..., reference, price_error=abs(value.call-reference), median_seconds=median(times)))
end

function price_convergence(dir, contract=ASIAN_CALL)
    mkpath(dir)
    reference = price_reference(dir, contract)
    order, cutoff = 12, 32
    plan = call_quadrature(order, cutoff, contract)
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
                                        n_max=10_000, initial_indicator=contract.startup(zeta))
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
