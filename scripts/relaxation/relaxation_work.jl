# Work and precision for fractional relaxation (Figures 1 and 2):
#   julia --threads=1 --startup-file=no --project=. scripts/relaxation/relaxation_work.jl \
#       OUTPUT_DIR SETTINGS_DIR [equilibrium|forced|both]
# SETTINGS_DIR holds the archived linear-work/ and forced-work/ folders. Their
# settings are measured again, and the endpoint search can add a setting that
# reaches the 0.1-second budget on another machine.
using CaputoDiffEq
using LinearAlgebra, MittagLeffler, Printf, QuadGK, SpecialFunctions, Statistics

"""Warm up once, then time three complete solves on the supplied mesh."""
function measure_relaxation(prob, alg)
    sol = solve(prob, alg)
    @assert last(sol.t) == prob.T && all(>(0), diff(sol.t))
    samples = ntuple(3) do _
        GC.gc()
        @elapsed solve(prob, alg)
    end
    return sol, samples, mean(samples)
end

"""Measure an admissible endpoint within 10% of the budget, when timing permits."""
function cover_budget!(observe, seconds, adaptive; budget=0.1)
    work(setting) = adaptive ? -log2(setting) : log2(setting)
    setting_at(level) = adaptive ? exp2(-level) : Float64(round(Int, exp2(level)))
    ordered() = sort(collect(keys(seconds)); by=work)
    level = maximum(work, keys(seconds))
    while seconds[last(ordered())] < budget
        level += 1
        observe(setting_at(level))
    end
    for _ in 1:15
        allpoints = ordered()
        under = filter(k -> seconds[k] <= budget, allpoints)
        isempty(under) && error("The coarsest setting already exceeds the time budget")
        best = last(under)
        seconds[best] >= 0.90budget && return best
        i = findfirst(k -> work(k) > work(best) && seconds[k] > budget, allpoints)
        isnothing(i) && return best
        above = allpoints[i]
        fraction = clamp(log(0.96budget / seconds[best]) / log(seconds[above] / seconds[best]), 0.15, 0.85)
        proposal = setting_at(work(best) + fraction * (work(above) - work(best)))
        haskey(seconds, proposal) && return best
        observe(proposal)
    end
    return last(filter(k -> seconds[k] <= budget, ordered()))
end

function equilibrium_work(root, settings_dir)
    T, alpha = 20.0, 0.6
    prob = CaputoODEProblem((u, p, t) -> 1 - u, 0.0, alpha, T)
    q0 = inv(gamma(1 + alpha))
    kernels = Dict{String,Any}()
    for target in (21, 255)
        model = WeakLocalApproximationBB2023(alpha, target; T, rule=:practical)
        kernels["Weak-Markovian $(length_of_basis(model))"] = model
    end
    methods = ["AB1 uniform", "AB1 graded", "PC uniform", "PC threshold", "PC graded",
               "AB1 adaptive", "PC adaptive", "Weak-Markovian 22", "Weak-Markovian 257"]
    # Keep the published settings, including probes above the budget. The
    # endpoint search can then add a matched setting on a different machine.
    archived = Dict(method => Float64[] for method in methods)
    open(joinpath(settings_dir, "linear-work", "timing-trials.csv")) do io
        columns = Dict(field => i for (i, field) in enumerate(split(readline(io), ',')))
        for line in eachline(io)
            fields = split(line, ',')
            push!(archived[fields[columns["method"]]], parse(Float64, fields[columns["setting"]]))
        end
    end
    dir = mkpath(joinpath(root, "linear-work"))
    open(joinpath(dir, "benchmark-T20.csv"), "w") do out
        println(out, "problem,method,setting,steps,nodal_error,terminal_error,mean_seconds")
        open(joinpath(dir, "timing-trials.csv"), "w") do trials
            println(trials, "method,setting,steps,seconds_1,seconds_2,seconds_3,mean_seconds,plotted")
            for method in methods
                adaptive = endswith(method, "adaptive")
                records = Dict{Float64,NamedTuple}()
                seconds = Dict{Float64,Float64}()
                function observe(setting)
                    n = adaptive ? 0 : Int(setting)
                    alg = if adaptive
                        constructor = startswith(method, "PC") ? PredictorCorrectorAdaptive : ExplicitEulerAdaptive
                        constructor(; α=alpha, ε=setting, dtmax=sqrt(setting), initial_indicator=q0, n_max=200_000)
                    else
                        h = T/n
                        n*h < T && (h = nextfloat(h))
                        if haskey(kernels, method)
                            WeakLocal(kernels[method], CaputoDiffEq.IMEXEuler(h))
                        else
                            exponent = method == "PC threshold" ? (1+alpha)/(2alpha) :
                                       method == "PC graded" ? (1+alpha)/alpha :
                                       method == "AB1 graded" ? 1/alpha : 1.0
                            mesh = exponent == 1 ? h : T .* ((0:n) ./ n) .^ exponent
                            startswith(method, "PC") ? PredictorCorrector(mesh) : ExplicitEuler(mesh)
                        end
                    end
                    sol, samples, elapsed = measure_relaxation(prob, alg)
                    steps = length(sol.t) - 1
                    @assert adaptive || steps == n
                    seconds[setting] = elapsed
                    records[setting] = (; steps, samples, elapsed, sol)
                    return elapsed
                end
                foreach(observe, archived[method])
                cover_budget!(observe, seconds, adaptive)
                for setting in sort(collect(keys(records)); rev=adaptive)
                    r = records[setting]
                    selected = r.elapsed <= 0.1
                    println(trials, join((method, setting, r.steps, r.samples..., r.elapsed, Int(selected)), ','))
                    selected || continue
                    errors = (abs(u - (1 - real(mittleff(alpha, -t^alpha)))) for (u,t) in zip(r.sol.u,r.sol.t))
                    nodal = maximum(errors)
                    terminal = abs(last(r.sol.u) - (1 - real(mittleff(alpha, -T^alpha))))
                    println(out, join(("linear",method,setting,r.steps,nodal,terminal,r.elapsed), ','))
                end
                flush(out)
                flush(trials)
                @printf("Equilibrium %s complete\n", method)
                flush(stdout)
            end
        end
    end
end

include(joinpath(@__DIR__, "oscillatory_work.jl"))

if abspath(PROGRAM_FILE) == @__FILE__
    2 <= length(ARGS) <= 3 ||
        error("Usage: relaxation_work.jl OUTPUT_DIR SETTINGS_DIR [equilibrium|forced|both]")
    root = abspath(ARGS[1])
    settings_dir = abspath(ARGS[2])
    example = length(ARGS) == 2 ? "both" : ARGS[3]
    example in ("equilibrium", "forced", "both") || error("Unknown experiment: $example")
    Threads.nthreads() == 1 || error("Use --threads=1 to reproduce the timings")
    BLAS.set_num_threads(1)
    example in ("equilibrium", "both") && equilibrium_work(root, settings_dir)
    example in ("forced", "both") && oscillatory_work(root, settings_dir)
end
