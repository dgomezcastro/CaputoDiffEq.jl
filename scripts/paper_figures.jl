# Generate raw observations for the manuscript PGFPlots figures.
# Run: julia --project=. scripts/paper_figures.jl /path/to/output-directory
# The adaptive rules are heuristic, as described in the manuscript.
using CaputoDiffEq
using SpecialFunctions, MittagLeffler, QuadGK
using Dates, Statistics, Printf, SHA

const OUTPUT = abspath(isempty(ARGS) ? get(ENV, "CAPUTO_RESULTS_DIR", joinpath(pwd(), "paper-results")) : ARGS[1])
mkpath(OUTPUT)
const NS = [64, 128, 256, 512, 1024]
# Finer meshes for PC uniform and PC graded only, so that these two curves
# cover a wider range of solve times. An empty value disables them.
const PC_EXTRA_NS = let raw = strip(get(ENV, "CAPUTO_PC_EXTRA_N", "2048,4096"))
    isempty(raw) ? Int[] : parse.(Int, split(raw, ','))
end
issorted(PC_EXTRA_NS) && allunique(PC_EXTRA_NS) && all(>(maximum(NS)), PC_EXTRA_NS) ||
    error("CAPUTO_PC_EXTRA_N must list increasing mesh sizes larger than $(maximum(NS))")
const FINAL_TIME = parse(Float64, get(ENV, "CAPUTO_FINAL_TIME", "20"))
isfinite(FINAL_TIME) && FINAL_TIME > 0 || error("CAPUTO_FINAL_TIME must be finite and positive")
const EPSILONS = 2.0 .^ (-4:-1:-8)
const REPEATS = parse(Int, get(ENV, "CAPUTO_TIMING_REPEATS", "3"))
# Coarse Riccati reference; the fine reference uses twice as many intervals.
# The default keeps the refinement check below 5% of the smallest displayed
# error when the finest test mesh has 4096 intervals.
const REFERENCE_N = parse(Int, get(ENV, "CAPUTO_REFERENCE_N", "32768"))
REPEATS >= 1 || error("CAPUTO_TIMING_REPEATS must be positive")
REFERENCE_N >= 1024 || error("CAPUTO_REFERENCE_N must be at least 1024")
const RECORDS = NamedTuple[]
const KERNEL_RECORDS = NamedTuple[]
# A continuous, piecewise linear reconstruction with the known t^alpha startup
# term removed/restored. This prevents a reference-grid first-cell artifact.
function reference_function(sol, alpha, leading)
    remainder = sol.u .- leading .* sol.t .^ alpha
    return function (t)
        t <= sol.t[1] && return sol.u[1]
        t >= sol.t[end] && return sol.u[end]
        j = searchsortedlast(sol.t, t)
        theta = (t - sol.t[j]) / (sol.t[j+1] - sol.t[j])
        (1-theta)*remainder[j] + theta*remainder[j+1] + leading*t^alpha
    end
end

graded_grid(T, N, r) = T .* (collect(0:N) ./ N) .^ r

function benchmark(problem, algorithm, reference, problem_name, method, setting;
                   setup_seconds=0.0)
    # Warm up the same algorithm and input types, then time only solve().
    sol = solve(problem, algorithm)
    elapsed = Float64[]
    allocations = Int[]
    for _ in 1:REPEATS
        GC.gc()
        run = @timed solve(problem, algorithm)
        push!(elapsed, run.time)
        push!(allocations, run.bytes)
        sol = run.value
    end
    sol.t[end] == problem.T || error("Incomplete solve for $problem_name / $method")
    errors = abs.(sol.u .- reference.(sol.t))
    push!(RECORDS, (problem=problem_name, method=method, setting=Float64(setting),
        steps=length(sol.t)-1, hmax=maximum(diff(sol.t)),
        nodal_error=maximum(errors), terminal_error=last(errors),
        seconds=median(elapsed), allocated_bytes=round(Int, median(allocations)),
        setup_seconds=setup_seconds))
    @printf("%-8s %-20s setting=%-10.4g steps=%6d error=%.4e median=%.4fs\n",
        problem_name, method, setting, length(sol.t)-1, maximum(errors), median(elapsed))
    flush(stdout)
    sol
end

function comparisons(problem, reference, name, initial_indicator)
    alpha, T = problem.α, problem.T
    for N in NS
        benchmark(problem, ExplicitEuler(T/N), reference, name, "AB1 uniform", N)
        benchmark(problem, ExplicitEuler(graded_grid(T,N,1/alpha)), reference,
            name, "AB1 graded", N)
        benchmark(problem, PredictorCorrector(T/N), reference, name, "PC uniform", N)
        benchmark(problem, PredictorCorrector(graded_grid(T,N,(1+alpha)/alpha)),
            reference, name, "PC graded", N)
    end
    # Same two PC configurations on the finer meshes; same timing protocol.
    for N in PC_EXTRA_NS
        benchmark(problem, PredictorCorrector(T/N), reference, name, "PC uniform", N)
        benchmark(problem, PredictorCorrector(graded_grid(T,N,(1+alpha)/alpha)),
            reference, name, "PC graded", N)
    end
    for epsilon in EPSILONS
        benchmark(problem, ExplicitEulerAdaptative(α=alpha, ε=epsilon,
            dtmax=sqrt(epsilon), n_max=200_000,
            initial_indicator=initial_indicator), reference, name, "AB1 adaptive", epsilon)
        benchmark(problem, PredictorCorrectorAdaptative(α=alpha, ε=epsilon,
            dtmax=sqrt(epsilon), n_max=200_000,
            initial_indicator=initial_indicator), reference, name, "PC adaptive", epsilon)
    end
    # Two factor counts expose the distinction between kernel and time errors.
    for target in (21,255)
        WeakLocalApproximationBB2023(alpha,target; T,rule=:practical) # warm the factory too
        GC.gc()
        setup = @timed WeakLocalApproximationBB2023(alpha,target; T,rule=:practical)
        approximation = setup.value
        factors = length_of_basis(approximation)
        # t=T*x^(1/alpha) removes the integrable singularity of K at zero.
        kernel_error, quadrature_error = quadgk(0.0,1.0;rtol=1e-9) do x
            exact_mass = T^alpha/gamma(alpha+1)
            x == 0 && return exact_mass
            t = T*x^(1/alpha)
            abs(exact_mass - kernel(approximation,t)*(T/alpha)*x^(1/alpha-1))
        end
        push!(KERNEL_RECORDS,(problem=name,target_positive=target,m=approximation.m,
            n=approximation.n,factors=factors,T=T,rule=approximation.rule,
            optimized_zero=approximation.optimize_zero,l1=kernel_error,
            relative_l1=kernel_error/(T^alpha/gamma(alpha+1)),
            quadrature_error=quadrature_error))
        for N in NS
            benchmark(problem, WeakLocal(approximation,CaputoDiffEq.IMEXEuler(T/N)), reference,
                name, "Weak-Markovian $factors", N; setup_seconds=setup.time)
        end
    end
end

function write_tables()
    open(joinpath(OUTPUT,"benchmark-data.csv"),"w") do io
        println(io,"problem,method,setting,steps,hmax,nodal_error,terminal_error,median_seconds,allocated_bytes,kernel_setup_seconds")
        for r in RECORDS
            println(io,join((r.problem,r.method,r.setting,r.steps,r.hmax,r.nodal_error,
                r.terminal_error,r.seconds,r.allocated_bytes,r.setup_seconds),','))
        end
    end
end

function source_digest()
    source=sort(filter(p->endswith(p,".jl"),
        [joinpath(root,f) for (root,_,files) in walkdir(dirname(pathof(CaputoDiffEq))) for f in files]))
    io=IOBuffer()
    for path in source
        write(io,relpath(path,dirname(dirname(pathof(CaputoDiffEq)))),UInt8(0),read(path),UInt8(0))
    end
    bytes2hex(sha256(take!(io)))
end

# Linear experiment: the settings explicitly present in the original notebook.
linear=CaputoODEProblem((u,p,t)->1-u,0.0,0.6,FINAL_TIME)
linear_reference(t)=t==0 ? 0.0 : 1-mittleff(linear.α,-t^linear.α)
linear_indicator=1/gamma(linear.α+1)
comparisons(linear,linear_reference,"linear",linear_indicator)
write_tables()

# Finance experiment: the final alpha assignment in the manuscript is used.
const RHO=-0.64
const NU=0.39
const KAPPA=1.15
const XI=1.0
riccati(u,p,t)=-(XI^2+im*XI)/2+(im*RHO*NU*XI-KAPPA)*u+NU^2*u^2/2
finance=CaputoODEProblem(riccati,0.0+0.0im,0.75,FINAL_TIME)
rg=(1+finance.α)/finance.α
println("Computing two graded Riccati references: N=$REFERENCE_N and N=$(2REFERENCE_N)"); flush(stdout)
coarse=solve(finance,PredictorCorrector(graded_grid(finance.T,REFERENCE_N,rg)))
fine=solve(finance,PredictorCorrector(graded_grid(finance.T,2REFERENCE_N,rg)))
leading=riccati(finance.u0,nothing,0.0)/gamma(finance.α+1)
coarse_reference=reference_function(coarse,finance.α,leading)
finance_reference=reference_function(fine,finance.α,leading)
reference_difference=maximum(abs.(fine.u .- coarse_reference.(fine.t)))
println("Riccati reference refinement difference = $reference_difference"); flush(stdout)
finance_indicator=abs((im*RHO*NU*XI-KAPPA)*riccati(finance.u0,nothing,0.0))/gamma(finance.α+1)
comparisons(finance,finance_reference,"riccati",finance_indicator)
write_tables()
smallest_riccati_error = minimum(r.nodal_error for r in RECORDS if r.problem == "riccati")
reference_error_ratio = reference_difference / smallest_riccati_error
println("Reference refinement / smallest displayed Riccati error = $reference_error_ratio")
reference_error_ratio < 0.05 || error("Refine the Riccati reference: its comparison difference exceeds 5% of a displayed error")

# Reproduce trajectories from the corrected, uncapped heuristic controller.
trajectory_tolerances=2.0 .^ (-4:-2:-10)
trajectory_rows=NamedTuple[]
trajectory_summary=NamedTuple[]
for epsilon in trajectory_tolerances
    alg=PredictorCorrectorAdaptative(α=finance.α, ε=epsilon,dtmax=Inf,
        n_max=200_000,initial_indicator=finance_indicator)
    sol=solve(finance,alg)
    errors=abs.(sol.u .- finance_reference.(sol.t))
    push!(trajectory_summary,(epsilon=epsilon,steps=length(sol.t)-1,
        hmax=maximum(diff(sol.t)),nodal_error=maximum(errors),terminal_error=last(errors)))
    for (t,u) in zip(sol.t,sol.u)
        push!(trajectory_rows,(epsilon=epsilon,t=t,re=real(u),im=imag(u)))
    end
end
open(joinpath(OUTPUT,"finance-trajectories.csv"),"w") do io
    println(io,"epsilon,t,real,imag")
    for r in trajectory_rows
        println(io,join((r.epsilon,r.t,r.re,r.im),','))
    end
end
open(joinpath(OUTPUT,"trajectory-summary.csv"),"w") do io
    println(io,"epsilon,steps,hmax,nodal_error,terminal_error")
    for r in trajectory_summary
        println(io,join((r.epsilon,r.steps,r.hmax,r.nodal_error,r.terminal_error),','))
    end
end
open(joinpath(OUTPUT,"reference-finance.csv"),"w") do io
    println(io,"t,real,imag")
    for (t,u) in zip(fine.t,fine.u)
        println(io,join((t,real(u),imag(u)),','))
    end
end
# A display subset of the graded reference, including both endpoints.
open(joinpath(OUTPUT,"trajectory-reference.csv"),"w") do io
    println(io,"t,real,imag")
    for i in unique(round.(Int, range(1,length(fine.t),length=513)))
        println(io,join((fine.t[i], real(fine.u[i]), imag(fine.u[i])),','))
    end
end
open(joinpath(OUTPUT,"kernel-errors.csv"),"w") do io
    println(io,"problem,target_positive,m,n,factors,T,rule,optimized_zero,kernel_l1_error,relative_l1_error,quadrature_error_estimate")
    for r in KERNEL_RECORDS
        println(io,join(values(r),','))
    end
end
for file in ("Project.toml","Manifest.toml")
    path = joinpath(dirname(Base.active_project()),file)
    isfile(path) && cp(path,joinpath(OUTPUT,file);force=true)
end
open(joinpath(OUTPUT,"run-metadata.txt"),"w") do io
    println(io,"Generated UTC: ",now(UTC))
    println(io,"Julia: ",VERSION)
    println(io,"OS: ",Sys.KERNEL," / ",Sys.ARCH)
    println(io,"CPU: ",Sys.cpu_info()[1].model)
    println(io,"Julia threads: ",Threads.nthreads())
    println(io,"Source SHA256 (sorted relative src paths, NUL-separated contents): ",source_digest())
    println(io,"Driver SHA256: ",bytes2hex(sha256(read(@__FILE__))))
    println(io,"Timing repeats: ",REPEATS,"; one warm-up; GC before each run; median wall time")
    println(io,"N values: ",NS,"; epsilon values: ",EPSILONS)
    println(io,"Additional N values for PC uniform and PC graded only: ",PC_EXTRA_NS)
    println(io,"Linear: alpha=0.6,T=$FINAL_TIME,u0=0; 1-E_alpha(-t^alpha) via MittagLeffler.mittleff")
    println(io,"Riccati: alpha=0.75,T=$FINAL_TIME,u0=0,xi=1,rho=-0.64,nu=0.39,kappa=1.15")
    println(io,"Riccati reference: graded PC N=",2REFERENCE_N,",r=",rg)
    println(io,"Reference comparison N=",REFERENCE_N," versus N=",2REFERENCE_N,
        " maximum difference at fine nodes with singularity-corrected interpolation: ",reference_difference)
    println(io,"Reference refinement / smallest displayed Riccati error: ",reference_error_ratio)
    println(io,"Reference refinement is an empirical check, not a certified error bound.")
    println(io,"Errors: maximum at each solver's own nodes; terminal errors also saved; no interpolation of test solutions.")
    println(io,"Adaptive AB1 and PC dtmax=sqrt(epsilon); exact analytic startup indicators.")
    println(io,"Trajectory plot: PC dtmax=Inf, epsilon=",trajectory_tolerances,"; heuristic, no tolerance guarantee.")
    println(io,"Weak-Markovian methods: BB2023 practical rule (Section 4.2), T matched to problem; target positive-node counts 21 and 255; optimized zero mode (Remark 2.14). Actual factors: linear 22/257, Riccati 21/253; m,n saved in kernel-errors.csv.")
    println(io,"Both factor budgets use identical IMEX time grids. These are factor-refinement comparisons, not a claim that the larger kernel or its time discretisation is fully converged.")
    println(io,"Warmed kernel setup excluded from solve timing; setup times, L1 kernel errors and quadrature estimates saved separately. IMEX Euler time integrator unchanged.")
    println(io,"Arithmetic: Float64 / ComplexF64. Raw observations for the LaTeX plots.")
end
println("Wrote raw data and provenance to $OUTPUT")
