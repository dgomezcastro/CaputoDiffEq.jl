# julia --project=. scripts/forced_work_precision.jl /path/to/Overleaf/figures/reproducibility
using CaputoDiffEq, LinearAlgebra, Statistics, Printf

module OscillatoryRelaxation
include("forced_relaxation.jl")
end

# Guide the endpoint search by measured solve time alone. Each refinement
# setting is warmed once and measured three times. Save every trial, including
# the probes that bracket the timing window.
const TIME_BUDGET = 0.1
const METHODS = ("AB1 uniform","AB1 graded","PC uniform","PC graded",
                 "AB1 adaptive","PC adaptive","Weak-Markovian 21","Weak-Markovian 253")
const COARSE_PC_INTERVALS = (8, 12, 16, 24, 32, 48)
# Supplement the fast end of the T=20 adaptive PC curve in k = -log2(epsilon).
const FAST_ADAPTIVE_PC_LEVELS = ((2.0:0.5:3.5)..., (4.0:0.25:5.75)...)

function measure(prob, method, level, kernels)
    adaptive = endswith(method,"adaptive")
    n = adaptive ? 0 : round(Int,exp2(level))
    setting = adaptive ? exp2(-level) : n
    cap = adaptive ? min(1.0,prob.T)*sqrt(setting) : nothing
    h = adaptive ? 0.0 : prob.T/n
    if !adaptive && n*h < prob.T
        h = nextfloat(h)
    end
    if adaptive
        constructor = startswith(method,"PC") ? PredictorCorrectorAdaptive : ExplicitEulerAdaptive
        algorithm = constructor(; α=prob.α, ε=setting, dtmax=cap,
                                initial_indicator=OscillatoryRelaxation.startup(), n_max=200_000)
    elseif haskey(kernels,method)
        algorithm = WeakLocal(kernels[method],CaputoDiffEq.IMEXEuler(h))
    else
        pc = startswith(method,"PC")
        constructor = pc ? PredictorCorrector : ExplicitEuler
        mesh = endswith(method,"graded") ? prob.T .* ((0:n)./n).^(pc ? 3 : 2) : h
        algorithm = constructor(mesh)
    end
    sol = solve(prob,algorithm)
    steps = length(sol.t)-1
    @assert last(sol.t) == prob.T && all(>(0),diff(sol.t)) && (adaptive || steps == n)
    samples = ntuple(3) do _
        GC.gc()
        @elapsed solve(prob,algorithm)
    end
    seconds = median(samples)
    return (;level,setting,cap,steps,seconds,samples,sol)
end

# level is log2(N) on prescribed meshes and -log2(epsilon) on adaptive
# meshes. Regular points use a fixed grid in level. Interpolate only the
# trial *setting*: every endpoint shown has its own measured median.
function sample_curve(prob,method,kernels)
    lower, upper = endswith(method,"graded") ? (0.92,0.96).*TIME_BUDGET : (0.96,1.0).*TIME_BUDGET
    target = (lower + upper)/2
    adaptive = endswith(method,"adaptive")
    initial_level = adaptive && prob.T <= 1 ? 12.0 : 6.0
    increment = adaptive && prob.T > 1 ? 0.5 : 1.0
    coarse_levels = if prob.T == 20 && method == "PC graded"
        log2.(COARSE_PC_INTERVALS)
    elseif prob.T == 20 && method == "PC adaptive"
        FAST_ADAPTIVE_PC_LEVELS
    else
        ()
    end
    levels = Iterators.flatten((coarse_levels, Iterators.countfrom(initial_level,increment)))
    trials = NamedTuple[]
    selected = Int[]
    for level in levels
        trial = measure(prob,method,level,kernels)
        push!(trials,trial)
        if trial.seconds <= upper
            push!(selected,length(trials))
            trial.seconds >= lower && return trials,selected
        else
            break
        end
    end
    isempty(selected) && error("First timing already exceeds budget: T=$(prob.T), $method")
    left, right = trials[last(selected)],last(trials)
    for _ in 1:18
        fraction = clamp(log(target/left.seconds)/log(right.seconds/left.seconds),0.15,0.85)
        level = left.level + fraction*(right.level-left.level)
        if !adaptive && right.steps-left.steps <= 1
            break
        end
        if !adaptive
            level = log2(clamp(round(Int,exp2(level)),left.steps+1,right.steps-1))
        end
        trial = measure(prob,method,level,kernels)
        push!(trials,trial)
        if lower <= trial.seconds <= upper
            push!(selected,length(trials))
            return trials,selected
        elseif trial.seconds < lower
            left = trial
        else
            right = trial
        end
    end
    # A timer can jump across a narrow band on a shared or slower machine.
    # Preserve the actual nearest admissible endpoint after the regular grid.
    eligible = [i for i in last(selected):length(trials)
                if trials[i].level>=trials[last(selected)].level && trials[i].seconds<=upper]
    best = eligible[argmax([trials[i].seconds for i in eligible])]
    best == last(selected) || push!(selected,best)
    return trials,selected
end

# Place three further settings between the finest adaptive observations.
# Geometric means in epsilon bisect the spacing in -log2(epsilon).
function fine_levels(levels)
    return [(levels[i]+levels[i+1])/2 for i in max(1,length(levels)-3):length(levels)-1]
end

function write_observation(io,prob,method,r,kernels,refs)
    errors = (abs(u-get!(() -> OscillatoryRelaxation.reference(t),refs,t))
              for (u,t) in zip(r.sol.u,r.sol.t))
    terminal = abs(last(r.sol.u)-get!(() -> OscillatoryRelaxation.reference(prob.T),refs,prob.T))
    ratio = haskey(kernels,method) ? kernels[method].r_N : ""
    cap = isnothing(r.cap) ? "" : r.cap
    println(io,join(("forced",prob.T,prob.α,method,r.setting,r.steps,maximum(errors),
                     terminal,r.seconds,cap,ratio),','))
end

function write_horizon(dir,prob,trial_file)
    suffix = prob.T==0.1 ? "0.1" : string(Int(prob.T))
    kernels = Dict("Weak-Markovian $m"=>WeakLocalApproximationJaber2019(prob.α,m,prob.T)
                   for m in (21,253))
    refs = Dict{Float64,Float64}()
    open(joinpath(dir,"benchmark-T"*suffix*".csv"),"w") do io
        println(io,"problem,T,alpha,method,setting,steps,nodal_error,terminal_error,median_seconds,cap,kernel_ratio")
        for method in METHODS
            trials, selected = sample_curve(prob,method,kernels)
            if endswith(method,"adaptive")
                for level in fine_levels([trials[i].level for i in selected])
                    trial = measure(prob,method,level,kernels)
                    push!(trials,trial)
                    trial.seconds <= TIME_BUDGET && push!(selected,length(trials))
                end
                sort!(selected; by=i->trials[i].level)
            end
            for (i,r) in pairs(trials)
                println(trial_file,join((prob.T,method,r.setting,r.steps,r.samples...,r.seconds,
                                         Int(i in selected)),','))
            end
            for i in selected
                write_observation(io,prob,method,trials[i],kernels,refs)
            end
            finish = trials[last(selected)]
            @printf("T=%g %-20s n=%d rows=%d endpoint=%.4f s\n",prob.T,method,finish.steps,
                    length(selected),finish.seconds)
            flush(io)
            flush(trial_file)
            flush(stdout)
        end
    end
end

function forced_work_precision(root)
    dir = mkpath(joinpath(root,"forced-work"))
    open(joinpath(dir,"timing-trials.csv"),"w") do io
        println(io,"T,method,setting,steps,seconds_1,seconds_2,seconds_3,median_seconds,plotted")
        for T in (0.1,1.0,20.0)
            prob = CaputoODEProblem(OscillatoryRelaxation.forcing,0.0,OscillatoryRelaxation.ALPHA,T)
            write_horizon(dir,prob,io)
        end
    end
end

if abspath(PROGRAM_FILE)==@__FILE__
    BLAS.set_num_threads(1)
    forced_work_precision(only(ARGS))
end
