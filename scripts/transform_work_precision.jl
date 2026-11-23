# julia --project=. scripts/transform_work_precision.jl /path/to/Overleaf/figures/reproducibility
include("short_horizon_adaptive.jl")
using Printf, Statistics

const TRANSFORM_METHODS = ("AB1 uniform", "AB1 graded", "PC uniform", "PC graded",
                           "AB1 adaptive", "PC adaptive", "Weak-Markovian 21", "Weak-Markovian 253")
const TARGET_SECONDS = 0.15

# The existing figure files have different headers but these columns agree.
function read_transform_records(path, problem)
    records = NamedTuple[]
    open(path) do io
        columns = Dict(name => i for (i,name) in enumerate(split(readline(io),',')))
        for line in eachline(io)
            fields = split(line,',')
            fields[columns["problem"]] == problem || continue
            push!(records,(; problem, method=String(fields[columns["method"]]),
                setting=parse(Float64,fields[columns["setting"]]), steps=parse(Int,fields[columns["steps"]]),
                nodal_error=parse(Float64,fields[columns["nodal_error"]]),
                terminal_error=parse(Float64,fields[columns["terminal_error"]]),
                median_seconds=parse(Float64,fields[columns["median_seconds"]])))
        end
    end
    return records
end

# Evaluate the same Padé function at every solver node. Compare binary64 and
# 1024-bit polynomial evaluation on meshes uniform in t and in t^(1/4).
function asian_work_reference(T, checks)
    coeff = AsianTransform.asian_coefficients(T,192)
    pade = AsianTransform.MeshExperiments.diagonal_pade(coeff,96)
    fast = (p=ComplexF64.(pade.p),q=ComplexF64.(pade.q))
    evaluate = AsianTransform.MeshExperiments.evaluate
    reference(t) = evaluate(fast,sqrt(sqrt(t)))
    for (name,power) in (("uniform_time",1),("uniform_quarter_root",4))
        grid = [T*x^power for x in range(0.0,1.0;length=1025)]
        discrepancy = maximum(abs(reference(t)-evaluate(pade,sqrt(sqrt(BigFloat(t))))) for t in grid)
        @assert discrepancy < 2e-14
        println(checks,join((T,name,length(grid),Float64(discrepancy)),','))
    end
    return AsianTransform.asian_problem(T,1.0im), 0.0, reference
end

function transform_algorithm(prob, method, setting, q0, kernels)
    if endswith(method,"adaptive")
        constructor = method == "PC adaptive" ? PredictorCorrectorAdaptive : ExplicitEulerAdaptive
        alg = constructor(; α=prob.α, ε=setting, dtmax=min(1.0,prob.T)*sqrt(setting),
                          initial_indicator=q0, n_max=200_000)
    else
        n = Int(setting)
        h = prob.T/n
        n*h < prob.T && (h=nextfloat(h))
        if startswith(method,"Weak-Markovian")
            alg = WeakLocal(kernels[method],CaputoDiffEq.IMEXEuler(h))
        else
            pc = startswith(method,"PC")
            r = pc ? (1+prob.α)/prob.α : 1/prob.α
            mesh = endswith(method,"graded") ? prob.T .* ((0:n)./n).^r : h
            alg = pc ? PredictorCorrector(mesh) : ExplicitEuler(mesh)
        end
    end
    return alg
end

function refine_transform(prob, method, setting, q0, reference, kernels)
    alg = transform_algorithm(prob,method,setting,q0,kernels)
    sol = solve(prob,alg)
    @assert last(sol.t)==prob.T && all(>(0),diff(sol.t))
    @assert endswith(method,"adaptive") || length(sol.t)-1 == setting
    samples = ntuple(3) do _
        GC.gc()
        @elapsed solve(prob,alg)
    end
    errors = (abs(u-reference(t)) for (u,t) in zip(sol.u,sol.t))
    return (; method, setting, steps=length(sol.t)-1, nodal_error=maximum(errors),
              terminal_error=abs(last(sol.u)-reference(prob.T)), median_seconds=median(samples)), samples
end

function transform_kernels(prob)
    kernels = (WeakLocalApproximationBB2023(prob.α,target; T=prob.T,rule=:practical) for target in (21,255))
    return Dict("Weak-Markovian "*string(length_of_basis(kernel))=>kernel for kernel in kernels)
end

# Re-evaluate each row minimum on exactly the same nodes using the degree-96
# European power series for T<=1 and the certified [40/40] Padé for T=20.
function check_european_work_references(root, output)
    comparisons = ForcedRelaxation.BenchmarkMeshes
    coefficients = comparisons.riccati_coefficients(96)
    pade = comparisons.diagonal_pade(coefficients,40)
    open(joinpath(output,"european-reference-checks.csv"),"w") do io
        println(io,"T,method,setting,steps,independent_reference,plotted_nodal_error,independent_nodal_error,maximum_reference_difference")
        for (T,suffix) in ((0.1,"0.1"),(1.0,"1"),(20.0,"20"))
            rows = read_transform_records(joinpath(output,"riccati-T"*suffix*".csv"),"riccati")
            best = argmin(r->r.nodal_error,rows)
            prob, q0, ref = european_benchmark(T,root)
            kernels = transform_kernels(prob)
            solution = solve(prob,transform_algorithm(prob,best.method,best.setting,q0,kernels))
            @assert length(solution.t) == best.steps+1
            plotted = maximum(abs(u-ref(t)) for (t,u) in zip(solution.t,solution.u))
            @assert isapprox(plotted,best.nodal_error; atol=4eps(Float64),rtol=0)
            independent_error, reference_difference = 0.0, 0.0
            for (t,u) in zip(solution.t,solution.u)
                z = sqrt(sqrt(BigFloat(t)))^3
                value = T<=1 ? evalpoly(z,coefficients) : comparisons.evaluate(pade,z)
                independent_error = max(independent_error,Float64(abs(u-value)))
                reference_difference = max(reference_difference,Float64(abs(ref(t)-value)))
            end
            name = T<=1 ? "series96" : "pade40"
            println(io,join((T,best.method,best.setting,best.steps,name,best.nodal_error,
                             independent_error,reference_difference),','))
        end
    end
end

function transform_work_precision(root)
    output = mkpath(joinpath(root,"transform-work"))
    open(joinpath(output,"asian-reference-checks.csv"),"w") do checks
        println(checks,"T,grid,points,max_evaluation_difference")
        open(joinpath(output,"new-timings.csv"),"w") do timings
            println(timings,"problem,T,method,setting,steps,seconds_1,seconds_2,seconds_3,median_seconds")
            for problem in ("riccati","asian"), (T,suffix) in ((0.1,"0.1"),(1.0,"1"),(20.0,"20"))
                source = problem=="riccati" ? joinpath("figure-runs","benchmark-T"*suffix*".csv") :
                                               joinpath("geometric-asian","transform-T"*suffix*".csv")
                original = read_transform_records(joinpath(root,source),problem)
                if T < 20
                    short = read_transform_records(joinpath(root,"adaptive-short","benchmark-T"*suffix*".csv"),problem)
                    filter!(r->!endswith(r.method,"adaptive"),original)
                    append!(original,short)
                end
                prob,q0,reference = problem=="riccati" ? european_benchmark(T,root) : asian_work_reference(T,checks)
                kernels = transform_kernels(prob)
                open(joinpath(output,problem*"-T"*suffix*".csv"),"w") do io
                    println(io,"problem,method,setting,steps,nodal_error,terminal_error,median_seconds")
                    for method in TRANSFORM_METHODS
                        baseline = filter(r->r.method==method,original)
                        for r in baseline
                            println(io,join(values(r),','))
                        end
                        last_record = last(baseline)
                        isadaptive = endswith(method,"adaptive")
                        level = isadaptive ? -log2(last_record.setting) : log2(last_record.setting)
                        count = 0
                        while last_record.median_seconds < TARGET_SECONDS
                            # Use half a level for all adaptive refinements and near the
                            # endpoint on prescribed meshes. Level is -log2(eps) or log2(N).
                            level += isadaptive || last_record.median_seconds >= 0.015 ? 0.5 : 1.0
                            setting = isadaptive ? exp2(-level) : Float64(round(Int,exp2(level)))
                            last_record, samples = refine_transform(prob,method,setting,q0,reference,kernels)
                            println(io,join((problem,values(last_record)...),','))
                            println(timings,join((problem,T,method,setting,last_record.steps,samples...,last_record.median_seconds),','))
                            count += 1
                        end
                        @printf("%s T=%g %-20s +%d N=%d median=%.4f error=%.3e\n",
                            problem,T,method,count,last_record.steps,last_record.median_seconds,last_record.nodal_error)
                        flush(stdout); flush(io); flush(timings)
                    end
                end
                flush(checks)
            end
        end
    end
    check_european_work_references(root,output)
end

if abspath(PROGRAM_FILE)==@__FILE__
    BLAS.set_num_threads(1)
    setprecision(1024) do
        transform_work_precision(abspath(only(ARGS)))
    end
end
