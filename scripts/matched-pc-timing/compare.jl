# Matched before/after timing of uniform PC. Run after other jobs finish.
using CaputoDiffEq, SpecialFunctions, MittagLeffler, Statistics, Printf, Dates, SHA

module BaselinePC
include("base_problem_types.jl")
include("base_predictor_corrector.jl")
end

const OUT=abspath(length(ARGS)>=1 ? ARGS[1] : joinpath(get(ENV, "CAPUTO_RESULTS_DIR", joinpath(pwd(), "paper-results")),"matched-pc-timing","results"))
const REFERENCE=abspath(length(ARGS)>=2 ? ARGS[2] :
    joinpath(get(ENV, "CAPUTO_RESULTS_DIR", joinpath(pwd(), "paper-results")),"reference-finance.csv"))
const BASE_COMMIT=strip(read(joinpath(@__DIR__,"baseline-commit.txt"),String))
const REPEATS=5
mkpath(OUT)

# Read the already-refined reference; generation/interpolation/error checking
# are outside every timed region and require no extra O(N²) reference solve.
function finance_reference(path)
    lines=readlines(path)
    length(lines)>=3 || error("missing reference samples")
    rows=[parse.(Float64,split(line,',')) for line in lines[2:end] if !isempty(strip(line))]
    ts=first.(rows)
    us=ComplexF64[row[2]+im*row[3] for row in rows]
    first(ts)==0 && last(ts)==20 && all(>(0),diff(ts)) || error("expected reference on [0,20]")
    lead=-(1+im)/(2gamma(1.75))
    remainder=us.-lead.*ts.^0.75
    return t->begin
        t<=first(ts) && return first(us)
        t>=last(ts) && return last(us)
        j=searchsortedlast(ts,t)
        theta=(t-ts[j])/(ts[j+1]-ts[j])
        (1-theta)*remainder[j]+theta*remainder[j+1]+lead*t^0.75
    end
end

linear(u,p,t)=p-u
riccati(u,p,t)=-(p.xi^2+im*p.xi)/2+(im*p.rho*p.nu*p.xi-p.kappa)*u+p.nu^2*u^2/2
linear_exact(t)=iszero(t) ? 0.0 : 1-mittleff(0.6,-t^0.6)
const PARAMS=(rho=-0.64,nu=0.39,kappa=1.15,xi=1.0)
const FINANCE_EXACT=finance_reference(REFERENCE)
const PROBLEMS=((name="linear",f=linear,u0=0.0,alpha=0.6,p=1.0,reference=linear_exact),
    (name="riccati",f=riccati,u0=0.0+0.0im,alpha=0.75,p=PARAMS,reference=FINANCE_EXACT))
const SUMMARY=NamedTuple[]
const SAMPLES=NamedTuple[]

function run_case(example,N)
    T=20.0
    h=T/N
    oldprob=BaselinePC.CaputoODEProblem(example.f,example.u0,example.alpha,T,example.p)
    newprob=CaputoODEProblem(example.f,example.u0,example.alpha,T,example.p)
    oldalg=BaselinePC.PredictorCorrector(h)
    newalg=PredictorCorrector(h)
    oldsolve=()->BaselinePC.solve(oldprob,oldalg)
    newsolve=()->solve(newprob,newalg)
    # Full warm-up for each input/state type before collecting samples.
    oldsol=oldsolve()
    newsol=newsolve()
    oldtimes,newtimes=Float64[],Float64[]
    oldbytes,newbytes=Int[],Int[]
    for repetition in 1:REPEATS
        order=isodd(repetition) ? (("baseline",oldsolve),("reviewed",newsolve)) :
            (("reviewed",newsolve),("baseline",oldsolve))
        for (method,callsolve) in order
            GC.gc()
            run=@timed callsolve()
            if method=="baseline"
                oldsol=run.value
                push!(oldtimes,run.time);push!(oldbytes,run.bytes)
            else
                newsol=run.value
                push!(newtimes,run.time);push!(newbytes,run.bytes)
            end
            push!(SAMPLES,(problem=example.name,N=N,method=method,repetition=repetition,
                seconds=run.time,allocated_bytes=run.bytes,gc_seconds=run.gctime))
        end
    end
    oldsol.t==newsol.t || error("comparison meshes differ")
    oldsol.t[end]==T || error("incomplete baseline mesh")
    all(isfinite,oldsol.u)&&all(isfinite,newsol.u) || error("nonfinite trajectory")
    exact=example.reference.(newsol.t)
    olderror=maximum(abs.(oldsol.u.-exact))
    newerror=maximum(abs.(newsol.u.-exact))
    difference=maximum(abs.(oldsol.u.-newsol.u))
    row=(problem=example.name,N=N,baseline_seconds=median(oldtimes),
        reviewed_seconds=median(newtimes),speed_ratio=median(oldtimes)/median(newtimes),
        baseline_allocated_bytes=Int(median(oldbytes)),reviewed_allocated_bytes=Int(median(newbytes)),
        allocation_ratio=median(oldbytes)/median(newbytes),baseline_nodal_error=olderror,
        reviewed_nodal_error=newerror,maximum_solution_difference=difference)
    push!(SUMMARY,row)
    @printf("%s N=%d: median %.6fs -> %.6fs (%.2fx); allocations %d -> %d; errors %.6g -> %.6g; difference %.3g\n",
        example.name,N,row.baseline_seconds,row.reviewed_seconds,row.speed_ratio,
        row.baseline_allocated_bytes,row.reviewed_allocated_bytes,olderror,newerror,difference)
    flush(stdout)
end

for example in PROBLEMS,N in (256,1024)
    run_case(example,N)
end

function save_csv(path,rows)
    open(path,"w") do io
        println(io,join(keys(first(rows)),','))
        for row in rows
            println(io,join(values(row),','))
        end
    end
end
save_csv(joinpath(OUT,"summary.csv"),SUMMARY)
save_csv(joinpath(OUT,"samples.csv"),SAMPLES)
open(joinpath(OUT,"metadata.txt"),"w") do io
    println(io,"Generated UTC: ",now(UTC))
    println(io,"Julia: ",VERSION,"; threads: ",Threads.nthreads())
    println(io,"CPU: ",Sys.cpu_info()[1].model,"; OS: ",Sys.KERNEL,"; arch: ",Sys.ARCH)
    println(io,"Original commit: ",BASE_COMMIT)
    println(io,"Baseline types and PC body extracted verbatim; unrelated original modules/dependencies not loaded.")
    println(io,"Reviewed package source: ",pathof(CaputoDiffEq))
    println(io,"Protocol: same process/input/mesh/hardware; full warm-up per algorithm/case; median 5; GC before each sample; alternating order.")
    println(io,"Solve timings include output/weight allocation and cache construction, exclude compilation/reference generation/error evaluation.")
    println(io,"T=20; N=256,1024; both initial states zero; these cases do not exercise the baseline nonzero-u0 defect.")
    println(io,"Neither implementation is altered to equalize outputs. Errors and their maximum difference are reported.")
    println(io,"Linear reference exact Mittag-Leffler; Riccati reference an existing refined numerical trajectory, not a certified exact solution.")
    println(io,"Reference: ",REFERENCE,"; SHA256: ",bytes2hex(sha256(read(REFERENCE))))
    println(io,"This measures the revised uniform PC implementation, not historical figure timing protocols or graded/adaptive methods.")
    for file in ("base_problem_types.jl","base_predictor_corrector.jl","compare.jl")
        println(io,file," SHA256: ",bytes2hex(sha256(read(joinpath(@__DIR__,file)))))
    end
    for relative in ("CaputoDiffEq.jl","ODEs/adams_common.jl","integral/RLIntegral.jl")
        path=joinpath(dirname(pathof(CaputoDiffEq)),relative)
        println(io,"reviewed ",relative," SHA256: ",bytes2hex(sha256(read(path))))
    end
end
