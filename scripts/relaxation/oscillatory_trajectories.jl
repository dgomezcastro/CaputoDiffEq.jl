# Sampled trajectory errors for oscillatory relaxation (Table 1) and checks of
# its reference solution:
#   julia --project=. scripts/relaxation/oscillatory_trajectories.jl OUTPUT_DIR
using CaputoDiffEq, QuadGK, SpecialFunctions, Statistics

module BenchmarkMeshes
include(joinpath(@__DIR__, "..", "shared", "mesh_comparison.jl"))
end

const T = 20.0
const ALPHA = 0.5
const CENTER = 10.0
const WIDTH = 1/40

# sin(4 atan(x)) and its time derivative, x=(t-CENTER)/WIDTH.
function load(t)
    x = (t-CENTER)/WIDTH
    return 4x*(1-x^2)/(1+x^2)^2
end
function load_derivative(t)
    x = (t-CENTER)/WIDTH
    return 4*(1-6x^2+x^4)/(WIDTH*(1+x^2)^3)
end
forcing(u, p, t) = load(t)-u
startup() = abs(load(0.0))/gamma(1+ALPHA)

# The lag substitution s=y^2 removes the integrable kernel singularity.
# Split the quadrature around the pulse so its narrow lobes are resolved
# even when they are far from both ends of the integration interval.
function convolution(integrand, t)
    t == 0 && return 0.0
    breaks = [0.0, sqrt(t)]
    for offset in (-8, -2, 0, 2, 8)
        time = CENTER + WIDTH*offset
        0 < time < t && push!(breaks, sqrt(t-time))
    end
    return first(quadgk(integrand, sort!(breaks)...; rtol=2e-12, atol=2e-14))
end
reference(t) = convolution(y -> 2*(1/sqrt(pi)-y*erfcx(y))*load(t-y^2), t)

function check_reference(dir)
    # Independent step response, obtained by integration by parts. This
    # form uses g' and the primitive of the resolvent instead of g and k.
    open(joinpath(dir,"reference-checks.csv"),"w") do io
        println(io,"t,convolution,step_response,difference")
        for t in (0.001,0.1,1.0,9.8,9.975,9.99,10.0,10.01,10.025,10.2,12.0,T)
            alternate = load(0.0)*(1-erfcx(sqrt(t))) +
                convolution(y -> 2y*(1-erfcx(y))*load_derivative(t-y^2), t)
            value = reference(t)
            difference = abs(value-alternate)
            @assert difference < 2e-11
            println(io,join((t,value,alternate,difference),','))
        end
    end
end

function measured_solve(prob, algorithm, repeats)
    sol = solve(prob, algorithm)
    @assert last(sol.t) == prob.T && all(>(0),diff(sol.t))
    times = Float64[]
    for _ in 1:repeats
        GC.gc()
        push!(times, @elapsed solve(prob, algorithm))
    end
    return sol, median(times)
end

# Equal steps in phase resolve all the extrema of g. Cubic grading in
# time also resolves the square-root startup of the exact trajectory.
function check_times(n)
    phase = range(atan(-CENTER/WIDTH),atan((T-CENTER)/WIDTH);length=n÷4+1)
    phase_times = clamp.(CENTER .+ WIDTH .* tan.(phase),0,T)
    return vcat(range(0,T;length=n+1),phase_times,T .* range(0,1;length=n÷4+1).^3)
end

function matched_experiment(dir)
    prob = CaputoODEProblem(forcing,0.0,ALPHA,T)
    runs = NamedTuple[]
    for k in 4:8
        scale = 2.0^-k
        alg = PredictorCorrectorAdaptive(; α=ALPHA, ε=scale, dtmax=sqrt(scale),
                                        n_max=200_000, initial_indicator=startup())
        sol, seconds = measured_solve(prob,alg,5)
        push!(runs,(; scale, mesh="adaptive", r="", sol, seconds))
        n = length(sol.t)-1
        h = T/n
        uniform = PredictorCorrector(n*h < T ? nextfloat(h) : h)
        sol, seconds = measured_solve(prob,uniform,5)
        @assert length(sol.t) == n+1
        push!(runs,(; scale, mesh="uniform", r=1.0, sol, seconds))
        x = collect(0:n) ./ n
        for side in (:left,:right)
            powers = if k == 8
                (1.25,1.5,2.0,2.5,3.0,3.5,4.0)
            elseif side == :left
                (1.5,3.0)
            else
                (3.0,)
            end
            for r in powers
                nodes = T .* x.^r
                side == :right && (nodes = reverse(T .- nodes))
                sol, seconds = measured_solve(prob,PredictorCorrector(nodes),5)
                @assert length(sol.t) == n+1
                mesh = side == :left ? "graded" : "right-graded"
                push!(runs,(; scale, mesh, r, sol, seconds))
            end
        end
    end
    all_nodes = reduce(vcat, (run.sol.t for run in runs))
    coarse = sort!(unique!(vcat(all_nodes,check_times(16384))))
    grid = sort!(unique!(vcat(coarse,check_times(32768))))
    values = reference.(grid)
    coarse_ids = searchsortedfirst.(Ref(grid),coarse)
    open(joinpath(dir,"forced-relaxation.csv"),"w") do io
        println(io,"epsilon,mesh,r,steps,steps_in_core,hmin,hmax,nodal,trajectory,peak_time,terminal,solve_ms,grid_points,refinement_change")
        for (;scale,mesh,r,sol,seconds) in runs
            h = diff(sol.t)
            errs = abs.(BenchmarkMeshes.reconstruct(sol,grid) .- values)
            peak, idx = findmax(errs)
            nodal = maximum(errs[searchsortedfirst.(Ref(grid),sol.t)])
            change = peak-maximum(errs[coarse_ids])
            @assert 0 <= change <= 1e-3*peak
            core = count(i -> CENTER-4WIDTH <= sol.t[i] && sol.t[i+1] <= CENTER+4WIDTH, eachindex(h))
            println(io,join((scale,mesh,r,length(h),core,minimum(h),maximum(h),nodal,peak,
                             grid[idx],last(errs),1000seconds,length(grid),change),','))
        end
    end
end

function forced_convergence(dir)
    for horizon in (0.1,1.0,T)
        prob = CaputoODEProblem(forcing,0.0,ALPHA,horizon)
        # The half-order kernel requires a fit valid at alpha=1/2.
        kernels = [WeakLocalApproximationJaber2019(ALPHA,m,horizon) for m in (21,253)]
        configs = BenchmarkMeshes.configurations(prob,startup();factor_kernels=kernels)
        ref_at_nodes = Dict{Float64,Float64}()
        suffix = horizon == 0.1 ? "0.1" : string(Int(horizon))
        open(joinpath(dir,"benchmark-T"*suffix*".csv"),"w") do io
            println(io,"problem,T,alpha,method,setting,steps,nodal_error,terminal_error,median_seconds,kernel_ratio")
            for config in configs
                sol, seconds = measured_solve(prob,config.algorithm,3)
                errs = [abs(u-get!(() -> reference(t),ref_at_nodes,t)) for (t,u) in zip(sol.t,sol.u)]
                method = replace(config.label,"Factors "=>"Weak-Markovian ")
                ratio = config.algorithm isa WeakLocal ? config.algorithm.weak_local_approximation.r_N : ""
                println(io,join(("forced",horizon,ALPHA,method,config.setting,length(sol.t)-1,
                                 maximum(errs),last(errs),seconds,ratio),','))
            end
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    dir = isempty(ARGS) ? get(ENV,"CAPUTO_RESULTS_DIR",joinpath(pwd(),"paper-results")) : only(ARGS)
    benchmark_dir = mkpath(joinpath(dir,"forced-relaxation"))
    check_reference(benchmark_dir)
    matched_experiment(dir)
    forced_convergence(benchmark_dir)
end
