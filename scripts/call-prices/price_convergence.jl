# Work and precision for one continuously monitored fixed-strike geometric Asian call.
#   julia --project=. scripts/call-prices/price_convergence.jl OUTPUT_DIR
include(joinpath(@__DIR__, "..", "shared", "rough_heston.jl"))

const PRICE_MATURITIES = (0.1, 1.0, 20.0)

price_directory(dir, T) = joinpath(dir, "T" * (isinteger(T) ? string(Int(T)) : string(T)))
const STRIKE = 100.0
const ASIAN_CALL = (; name="asian", problem=asian_problem, moment=asian_moment,
                    known_forward=false, startup=w -> 0.0)

# The Asian forward needs a first-moment solve. For the European call the
# forward is known, so only contour solves enter its interval count.
function call_quadrature(order, cutoff, contract=ASIAN_CALL; T, model=ASIAN)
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
    samples = [(; zeta, weight, prob=contract.problem(T, zeta, model))
               for (zeta,weight) in zip(arguments, weights)]
    forward = contract.known_forward ? model.spot * exp(model.rate * T) : 0.0
    return (; T, samples, forward, discount=exp(-model.rate*T), contract)
end

function call_value(plan, algorithm)
    total_steps, min_steps, max_steps = 0, typemax(Int), 0
    payoff = plan.forward
    for (zeta,weight,prob) in plan.samples
        sol = solve(prob, algorithm(zeta))
        @assert last(sol.t) == plan.T
        moment = plan.contract.moment(prob, sol, zeta)
        payoff += real(weight * moment)
        steps = length(sol.t) - 1
        total_steps += steps
        min_steps = min(min_steps, steps)
        max_steps = max(max_steps, steps)
    end
    call = plan.discount * payoff
    isfinite(call) || throw(DomainError(call, "nonfinite call price"))
    return (; call, total_steps, min_steps, max_steps)
end

function price_cutoff(T, contract)
    T == 0.1 && return 128
    T == 1 && return 32
    T == 20 && return contract.known_forward ? 4 : 8
    throw(ArgumentError("choose a validated Fourier cutoff for T=$T"))
end

function price_reference(dir, contract, T, cutoff)
    checks = NamedTuple[]
    # Change one input at a time to separate Fourier and time-grid effects.
    for (n,order,limit) in ((512,12,cutoff), (512,20,cutoff), (512,20,2cutoff),
                            (4096,20,2cutoff), (8192,20,2cutoff), (8192,20,4cutoff))
        plan = call_quadrature(order, limit, contract; T)
        alg = PredictorCorrector(T/n)
        value = call_value(plan, _ -> alg)
        push!(checks, (; T, K=STRIKE, steps=n, order, cutoff=limit,
                      transforms=length(plan.samples), value.call))
    end
    write_asian_csv(dir, "price-reference.csv", checks)
    return last(checks).call
end

function measure_price!(rows, method, setting, algorithm, plan, reference, order, cutoff)
    # Keep unsuccessful settings in the CSV; the other curves can still be computed.
    outcome = try
        value = call_value(plan, algorithm)
        (; value..., price_error=abs(value.call-reference), status="ok")
    catch err
        if err isa DomainError || (err isa ErrorException &&
            (startswith(err.msg, "adaptive step underflow") || occursin("reached n_max=", err.msg)))
            @warn "Pricing solve failed" method setting T=plan.T exception=err
            (; call=NaN, total_steps=NaN, min_steps=NaN, max_steps=NaN,
             price_error=NaN, status="solve failed")
        else
            rethrow()
        end
    end
    push!(rows, (; problem=plan.contract.name, T=plan.T, K=STRIKE, spot=ASIAN.spot, rate=ASIAN.rate,
                 v0=ASIAN.v0, theta=ASIAN.theta, alpha=ASIAN.alpha, kappa=ASIAN.kappa,
                 nu=ASIAN.nu, rho=ASIAN.rho, method, setting, order, cutoff,
                 transforms=length(plan.samples), reference, outcome...))
end

# Retain every PC grid from the timing study, including the trials used to
# bracket the complete price time of WM with 253 factors and 65536 intervals.
# Running the same grids on another machine preserves the price comparisons.
const PC_MATCHED_STEPS = Dict(
    ("european", 0.1) => (uniform=5994, graded=1435, threshold=1427),
    ("european", 1.0) => (uniform=6033, graded=1440, threshold=1432),
    ("european", 20.0) => (uniform=5941, graded=1424, threshold=1416),
    ("asian", 0.1) => (uniform=5994, graded=1433, threshold=1426),
    ("asian", 1.0) => (uniform=6001, graded=1433, threshold=1425),
    ("asian", 20.0) => (uniform=6035, graded=1446, threshold=1439),
)

function each_pc_extension(visit, plan)
    matched_steps = PC_MATCHED_STEPS[(plan.contract.name, plan.T)]
    power = (1 + ASIAN.alpha) / ASIAN.alpha
    for (mesh, matched) in pairs(matched_steps)
        last_power = mesh == :uniform ? 13 : 11
        # Coarse uniform and strongly graded grids are included in the common Adams sweep.
        first_power = mesh == :threshold ? 5 : 9
        counts = sort!(unique!(vcat(2 .^ (first_power:last_power), matched)))
        for n in counts
            if mesh == :uniform
                h = plan.T / n
                grid = n * h < plan.T ? nextfloat(h) : h
            else
                r = mesh == :threshold ? power / 2 : power
                grid = plan.T .* ((0:n) ./ n).^r
            end
            role = if n == matched
                n == last(counts) ? "both" : "matched"
            elseif n == last(counts)
                "finest"
            else
                nothing
            end
            visit("PC " * string(mesh), n, PredictorCorrector(grid), role)
        end
    end
end

function price_convergence(base_dir, contract, T)
    dir = mkpath(price_directory(base_dir, T))
    order, cutoff = 12, price_cutoff(T, contract)
    reference = price_reference(dir, contract, T, cutoff)
    plan = call_quadrature(order, cutoff, contract; T)
    rows = NamedTuple[]
    for (scheme, fixed, adaptive, power) in (("AB1", ExplicitEuler, ExplicitEulerAdaptive, 1/ASIAN.alpha),
                                              ("PC", PredictorCorrector, PredictorCorrectorAdaptive, (1+ASIAN.alpha)/ASIAN.alpha))
        for n in (32,64,128,256)
            for (mesh, grid) in (("uniform", T/n), ("graded", T .* ((0:n)./n).^power))
                alg = fixed(grid)
                measure_price!(rows, scheme*" "*mesh, n, _ -> alg, plan, reference, order, cutoff)
            end
        end
        for k in 3:7
            delta = 2.0^-k
            algorithm(zeta) = adaptive(; α=ASIAN.alpha, ε=delta*(1+abs(zeta)), dtmax=min(T,1)*sqrt(delta)/4,
                                        n_max=20_000, initial_indicator=contract.startup(zeta))
            measure_price!(rows, scheme*" adaptive", delta, algorithm, plan, reference, order, cutoff)
        end
    end
    fine_order, fine_cutoff = 20, 2cutoff
    fine_plan = call_quadrature(fine_order, fine_cutoff, contract; T)
    pc_checks = NamedTuple[]
    each_pc_extension(plan) do method, n, alg, role
        measure_price!(rows, method, n, _ -> alg, plan, reference, order, cutoff)
        if !isnothing(role)
            call = last(rows).call
            fine = call_value(fine_plan, _ -> alg)
            @assert fine.min_steps == fine.max_steps == n
            push!(pc_checks, (; T, K=STRIKE, method, steps=n, order, cutoff, call,
                              fine_order, fine_cutoff, fine_call=fine.call,
                              change=abs(fine.call-call), role))
        end
    end
    write_asian_csv(dir, "pc-quadrature.csv", pc_checks)
    measure_factors!(rows, plan, reference, order, cutoff)
    write_asian_csv(dir, "price-convergence.csv", rows)
    factor_quadrature_check(dir,contract,T,rows,order,cutoff)
end

function measure_factors!(rows, plan, reference, order, cutoff)
    T = plan.T
    for target in (21,255)
        kernel = WeakLocalApproximationBB2023(ASIAN.alpha, target; T=T, rule=:practical)
        method = "Weak-Markovian " * string(length_of_basis(kernel))
        for n in 2 .^ (5:16)
            alg = WeakLocal(kernel, CaputoDiffEq.IMEXEuler(T/n))
            measure_price!(rows, method, n, _ -> alg, plan, reference, order, cutoff)
        end
    end
end

function factor_quadrature_check(dir, contract, T, rows, order, cutoff)
    fine_order, fine_cutoff = 20, 2cutoff
    plan = call_quadrature(fine_order, fine_cutoff, contract; T)
    checks = NamedTuple[]
    for target in (21,255)
        kernel = WeakLocalApproximationBB2023(ASIAN.alpha, target; T, rule=:practical)
        method = "Weak-Markovian " * string(length_of_basis(kernel))
        base = last(filter(row -> row.method == method, rows))
        alg = WeakLocal(kernel, CaputoDiffEq.IMEXEuler(T/base.setting))
        value = call_value(plan, _ -> alg)
        push!(checks, (; T, K=STRIKE, method, steps=base.setting, order, cutoff,
                      call=base.call, fine_order, fine_cutoff, fine_call=value.call,
                      change=abs(value.call-base.call)))
    end
    write_asian_csv(dir, "factor-quadrature.csv", checks)
end

if abspath(PROGRAM_FILE) == @__FILE__
    dir = isempty(ARGS) ? joinpath(get(ENV, "CAPUTO_RESULTS_DIR", joinpath(pwd(), "paper-results")), "geometric-asian") : only(ARGS)
    for T in PRICE_MATURITIES
        price_convergence(dir, ASIAN_CALL, T)
    end
end
