# Work and precision for the European and geometric Asian calls:
#
#   julia --threads=1 --startup-file=no --project=. scripts/call-prices/call_prices.jl \
#       OUTPUT_DIR [european|asian] [T]
#
# For each payoff and maturity, every method is timed over a sequence of
# settings: interval counts N = 2^k for prescribed meshes and weak-Markovian
# grids, and indicator scales δ = 2^-k for adaptive meshes. Starting from
# N = 32 or δ = 1/8, the sweep goes to coarser settings until a valuation
# takes less than 1e-5 s, the price fails (it is not finite or violates the
# no-arbitrage bounds) or the number of steps stops decreasing, and to
# finer settings until it takes more than the budget of 0.1 s. One
# intermediate setting then places the last plotted point within 10% below
# the budget, as for the relaxation figures. Each time
# is the arithmetic mean of three complete valuations after one warm-up, with
# the quadrature rule, meshes and kernels constructed beforehand.
#
# Each folder OUTPUT_DIR/{european,geometric-asian}/T* receives
#   price-reference.csv   uniform PC prices with refined grids and Fourier rules,
#   price-convergence.csv the plotted prices, errors and mean times,
#   price-timings.csv     the three times of every measured setting,
#   quadrature-checks.csv each last plotted price with a refined Fourier rule,
#   black-scholes.csv     (European) the constant-variance check.
# The errors use the finest uniform PC price of price-reference.csv. The
# independent reference of reference_refinement.py replaces it afterwards.
include(joinpath(@__DIR__, "pricing.jl"))
using Printf

const BUDGET = 0.1
const FLOOR = 1e-5
const QUADRATURE_ORDER = 12

function failed_solve(err)
    err isa DomainError && return true
    err isa ErrorException || return false
    return startswith(err.msg, "adaptive step underflow") || occursin("reached n_max=", err.msg)
end

"""Warm up once, then time three complete valuations. A failed solve is recorded, not raised."""
function measure_valuation(plan, algorithm)
    value = try
        call_value(plan, algorithm)
    catch err
        failed_solve(err) || rethrow()
        @warn "Pricing solve failed: $(sprint(showerror, err))"
        return (; call = NaN, steps = 0, status = "solve failed", samples = (NaN, NaN, NaN), seconds = NaN)
    end
    samples = ntuple(3) do _
        GC.gc()
        @elapsed call_value(plan, algorithm)
    end
    return (; value..., status = "ok", samples, seconds = mean(samples))
end

is_adaptive(method) = method in ADAPTIVE_METHODS
setting_at(method, level) = is_adaptive(method) ? exp2(-level) : round(Int, exp2(level))
level_of(method, setting) = is_adaptive(method) ? -log2(setting) : log2(setting)
first_level(method) = is_adaptive(method) ? 3 : 5
coarsest_level(method) = is_adaptive(method) ? -10 : 1

"""Measure the settings of one method; return a dictionary setting => measurement."""
function sweep(observe, method)
    results = Dict{Real,NamedTuple}()
    measure(level) = get!(() -> observe(setting_at(method, level)), results, setting_at(method, level))
    usable(s) = results[s].status == "ok"
    level = first_level(method)
    m = measure(level)
    # Coarser settings until a valuation takes less than FLOOR. A very large
    # indicator scale can make the solution inaccurate enough that the adaptive
    # step shrinks again; the sweep stops before such a setting.
    while m.status == "ok" && m.seconds > FLOOR && level > coarsest_level(method)
        level -= 1
        coarser = measure(level)
        if coarser.status == "ok" && coarser.steps >= m.steps
            delete!(results, setting_at(method, level))
            break
        end
        m = coarser
    end
    level = first_level(method)
    while !(usable(setting_at(method, level)) && results[setting_at(method, level)].seconds > BUDGET)
        level += 1
        level <= 40 || error("$method did not exceed the time budget")
        measure(level)
    end
    for _ in 1:15
        under = [s for s in keys(results) if usable(s) && results[s].seconds <= BUDGET]
        isempty(under) && break
        best = argmax(s -> level_of(method, s), under)
        results[best].seconds >= 0.9BUDGET && break
        above = [s for s in keys(results) if usable(s) && results[s].seconds > BUDGET &&
                 level_of(method, s) > level_of(method, best)]
        isempty(above) && break
        next = argmin(s -> level_of(method, s), above)
        fraction = clamp(log(0.96BUDGET / results[best].seconds) /
                         log(results[next].seconds / results[best].seconds), 0.15, 0.85)
        level = level_of(method, best) + fraction * (level_of(method, next) - level_of(method, best))
        haskey(results, setting_at(method, level)) && break
        measure(level)
    end
    return results
end

"""Uniform PC prices on refined grids and Fourier rules, one input changed at a time."""
function price_reference(dir, contract, T, cutoff)
    checks = NamedTuple[]
    for (n, order, limit) in ((512, 12, cutoff), (512, 20, cutoff), (512, 20, 2cutoff),
                              (4096, 20, 2cutoff), (8192, 20, 2cutoff), (8192, 20, 4cutoff))
        plan = call_plan(contract, T, order, limit)
        value = call_value(plan, PredictorCorrector(T / n))
        push!(checks, (; T, K = STRIKE, steps = n, order, cutoff = limit,
                       transforms = length(plan.exponents), value.call))
    end
    write_asian_csv(dir, "price-reference.csv", checks)
    return last(checks).call
end

"""With constant variance the European price is the Black–Scholes price."""
function check_black_scholes(dir, T)
    model = merge(ASIAN, (; nu = 0.0, theta = ASIAN.v0))
    sd = sqrt(model.v0 * T)
    d1 = (log(model.spot / STRIKE) + (model.rate + model.v0 / 2) * T) / sd
    cdf(x) = erfc(-x / sqrt(2)) / 2
    exact = model.spot * cdf(d1) - STRIKE * exp(-model.rate * T) * cdf(d1 - sd)
    order, cutoff, steps = 20, 256, 64
    plan = call_plan(EUROPEAN_CALL, T, order, cutoff; model)
    value = call_value(plan, PredictorCorrector(T / steps))
    error = abs(value.call - exact)
    @assert error < 1e-10
    write_asian_csv(dir, "black-scholes.csv", [(; T, K = STRIKE, variance = model.v0,
                    rate = model.rate, steps, order, cutoff, call = value.call, exact, error)])
end

function call_prices(root, contract, T)
    dir = mkpath(price_directory(joinpath(root, contract.folder), T))
    cutoff = price_cutoff(T, contract)
    reference = price_reference(dir, contract, T, cutoff)
    contract.known_forward && check_black_scholes(dir, T)
    plan = call_plan(contract, T, QUADRATURE_ORDER, cutoff)
    fine_order, fine_cutoff = 20, 2cutoff
    fine_plan = call_plan(contract, T, fine_order, fine_cutoff)
    kernels = pricing_kernels(T)
    methods = ("AB1 uniform", "AB1 graded", "AB1 adaptive", "PC uniform", "PC threshold",
               "PC graded", "PC adaptive", sort!(collect(keys(kernels)); by = length)...)
    transforms = length(plan.exponents)
    model = plan.model
    prices, timings, checks = NamedTuple[], NamedTuple[], NamedTuple[]
    for method in methods
        results = sweep(method) do setting
            m = measure_valuation(plan, pricing_algorithm(plan, method, setting, kernels))
            @printf("  %-18s setting %-12.6g steps %7d  %.3e s  %s\n", method, setting, m.steps,
                    m.seconds, m.status)
            flush(stdout)
            m
        end
        settings = sort!(collect(keys(results)); by = s -> level_of(method, s))
        for setting in settings
            m = results[setting]
            plotted = m.status == "ok" && m.seconds <= BUDGET
            push!(timings, (; problem = contract.name, T, method, setting, transforms, steps = m.steps,
                            status = m.status, seconds_1 = m.samples[1], seconds_2 = m.samples[2],
                            seconds_3 = m.samples[3], mean_seconds = m.seconds, plotted = Int(plotted)))
            plotted || m.status != "ok" || continue
            push!(prices, (; problem = contract.name, T, K = STRIKE, model.spot, model.rate, model.v0,
                           model.theta, model.alpha, model.kappa, model.nu, model.rho, method, setting,
                           order = QUADRATURE_ORDER, cutoff, transforms, steps = m.steps, m.call,
                           reference, price_error = abs(m.call - reference), m.status,
                           mean_pricing_seconds = m.seconds))
        end
        # Refine the Fourier rule at the last plotted setting. An adaptive mesh
        # depends on the rule through its norm, so only fixed meshes are checked.
        last_plotted = settings[findlast(s -> results[s].status == "ok" && results[s].seconds <= BUDGET, settings)]
        if !is_adaptive(method)
            fine = call_value(fine_plan, pricing_algorithm(fine_plan, method, last_plotted, kernels))
            call = results[last_plotted].call
            push!(checks, (; T, K = STRIKE, method, setting = last_plotted, order = QUADRATURE_ORDER, cutoff,
                           call, fine_order, fine_cutoff, fine_call = fine.call, change = abs(fine.call - call)))
        end
        @printf("%s T=%g %-18s %2d settings, last plotted %s in %.3g s\n", contract.name, T, method,
                length(settings), string(last_plotted), results[last_plotted].seconds)
        flush(stdout)
    end
    write_asian_csv(dir, "price-convergence.csv", prices)
    write_asian_csv(dir, "price-timings.csv", timings)
    write_asian_csv(dir, "quadrature-checks.csv", checks)
end

if abspath(PROGRAM_FILE) == @__FILE__
    1 <= length(ARGS) <= 3 || error("Usage: call_prices.jl OUTPUT_DIR [european|asian] [T]")
    Threads.nthreads() == 1 || error("Use --threads=1 to reproduce the timings")
    BLAS.set_num_threads(1)
    root = abspath(ARGS[1])
    contracts = length(ARGS) >= 2 ? (ARGS[2] == "european" ? (EUROPEAN_CALL,) : (ASIAN_CALL,)) :
                (EUROPEAN_CALL, ASIAN_CALL)
    maturities = length(ARGS) == 3 ? (parse(Float64, ARGS[3]),) : PRICE_MATURITIES
    for contract in contracts, T in maturities
        call_prices(root, contract, T)
    end
end
