# julia --project=. scripts/linear_work_precision.jl /path/to/Overleaf/figures/reproducibility
include("transform_work_precision.jl")
using MittagLeffler

const LINEAR_TIME_WINDOW = (0.09, 0.10)

function extend_linear_curve(io, timings, prob, reference, kernels, baseline)
    method = last(baseline).method
    adaptive = endswith(method,"adaptive")
    level = adaptive ? -log2(last(baseline).setting) : log2(last(baseline).setting)
    lower, upper = LINEAR_TIME_WINDOW
    last(baseline).median_seconds >= lower && return
    stride = adaptive ? 0.75 : 1.0
    setting = last(baseline).setting
    q0 = inv(gamma(prob.α+1))
    for _ in 1:35
        trial_level = level + stride
        trial_setting = adaptive ? exp2(-trial_level) : Float64(round(Int,exp2(trial_level)))
        trial_setting == setting && break
        run, samples = refine_transform(prob,method,trial_setting,q0,reference,kernels)
        selected = run.median_seconds <= upper
        println(timings,join((method,run.setting,run.steps,samples...,run.median_seconds,Int(selected)),','))
        if !selected
            stride /= 2
            continue
        end
        println(io,join(("linear",values(run)...),','))
        @printf("%-18s intervals=%-7d median=%.6f s  error=%.5g\n",
                method,run.steps,run.median_seconds,run.nodal_error)
        flush(stdout)
        run.median_seconds >= lower && return
        level, setting = trial_level, trial_setting
    end
    error("Unable to reach the linear relaxation timing window for $method")
end

function linear_work_precision(root)
    baseline = read_transform_records(joinpath(root,"figure-runs","benchmark-T20.csv"),"linear")
    prob = CaputoODEProblem((u,p,t)->1-u,0.0,0.6,20.0)
    reference(t) = iszero(t) ? 0.0 : 1-mittleff(prob.α,-t^prob.α)
    kernels = transform_kernels(prob)

    output = mkpath(joinpath(root,"linear-work"))
    open(joinpath(output,"benchmark-T20.csv"),"w") do io
        println(io,"problem,method,setting,steps,nodal_error,terminal_error,median_seconds")
        open(joinpath(output,"timing-trials.csv"),"w") do timings
            println(timings,"method,setting,steps,seconds_1,seconds_2,seconds_3,median_seconds,plotted")
            for method in unique(r.method for r in baseline)
                curve = filter(r->r.method==method,baseline)
                for run in curve
                    println(io,join(values(run),','))
                end
                method == "PC graded" || extend_linear_curve(io,timings,prob,reference,kernels,curve)
            end
        end
    end
end

if abspath(PROGRAM_FILE)==@__FILE__
    BLAS.set_num_threads(1)
    linear_work_precision(abspath(only(ARGS)))
end
