# Run with the archived CaputoDiffEq.jl package as the active project.
using CaputoDiffEq, SpecialFunctions, MittagLeffler
using Printf, Statistics
include("check_riccati_reference.jl")

# A single forward scan evaluates the same piecewise affine reconstruction
# for every solver. Use its stored value exactly at a node.
function reconstruct(sol, grid)
    j = 1
    out = similar(sol.u, length(grid))
    for (i,t) in pairs(grid)
        while j < length(sol.t) && sol.t[j+1] <= t
            j += 1
        end
        if t == sol.t[j]
            out[i] = sol.u[j]
        else
            theta = (t-sol.t[j])/(sol.t[j+1]-sol.t[j])
            out[i] = sol.u[j] + theta*(sol.u[j+1]-sol.u[j])
        end
    end
    return out
end

function configurations(prob, indicator; factor_kernels=(
        WeakLocalApproximationBB2023(prob.α, target; T=prob.T, rule=:practical)
        for target in (21,255)))
    alpha,T = prob.α,prob.T
    rows = NamedTuple[]
    for (method, constructor, power) in (("AB1",ExplicitEuler,1/alpha),
                                        ("PC",PredictorCorrector,(1+alpha)/alpha))
        for n in (method == "AB1" ? (64,128,256,512,1024) : (64,128,256,512,1024,2048,4096))
            for (name,mesh) in (("uniform",T/n), ("graded",T.*((0:n)./n).^power))
                push!(rows,(;label=method*" "*name, setting=n, algorithm=constructor(mesh)))
            end
        end
        adaptive = method == "AB1" ? ExplicitEulerAdaptative : PredictorCorrectorAdaptative
        for eps in 2.0.^(-4:-1:-8)
            alg = adaptive(;α=alpha, ε=eps, dtmax=sqrt(eps), n_max=200000, initial_indicator=indicator)
            push!(rows,(;label=method*" adaptive", setting=eps, algorithm=alg))
        end
    end
    for kernel in factor_kernels
        for n in (64,128,256,512,1024)
            alg = WeakLocal(kernel,CaputoDiffEq.IMEXEuler(T/n))
            push!(rows,(;label="Factors "*string(length_of_basis(kernel)), setting=n, algorithm=alg))
        end
    end
    return rows
end

function uncapped_match(prob, indicator, count)
    # Choose the indicator scale using the accepted count alone. Counts
    # can jump, so search additional points if bisection skips this count.
    function trial(eps)
        alg = PredictorCorrectorAdaptative(; α=prob.α, ε=eps, dtmax=Inf,
                                           n_max=200000, initial_indicator=indicator)
        (;label="PC uncapped", setting=eps, algorithm=alg, n=length(solve(prob,alg).t)-1)
    end
    lo,hi = 2.0^-10,2.0^-8
    for _ in 1:24
        r = trial(sqrt(lo*hi))
        r.n == count && return r
        if r.n > count
            lo = r.setting
        else
            hi = r.setting
        end
    end
    for eps in range(lo*0.96,hi*1.04,length=201)
        r = trial(eps)
        r.n == count && return r
    end
    error("No uncapped run matched the prescribed step count")
end

function compare(io, name, prob, q0, ref; extra=())
    rows = configurations(prob,q0)
    append!(rows, extra)
    if name == "riccati"
        capped = only(r for r in rows if r.label == "PC adaptive" && r.setting == 2.0^-8)
        match = uncapped_match(prob,q0,length(solve(prob,capped.algorithm).t)-1)
        push!(rows,match)
    end
    sols = [solve(prob,r.algorithm) for r in rows]
    mesh = sort!(unique!(reduce(vcat,(s.t for s in sols))))
    refs = ref.(mesh)
    @assert all(s -> s.t[1] == 0 && s.t[end] == prob.T && all(>(0),diff(s.t)), sols)
    for (r,sol) in zip(rows,sols)
        values = reconstruct(sol,mesh)
        err,idx = findmax(abs.(values .- refs))
        native = maximum(abs.(sol.u .- refs[searchsortedfirst.(Ref(mesh),sol.t)]))
        @assert err >= native && reconstruct(sol,sol.t) == sol.u
        # Only time solvers meeting the error threshold. Precomputed meshes
        # and kernels are reused, and reference evaluation is excluded.
        elapsed_ms = NaN
        if err <= 1e-3
            workload() = reconstruct(solve(prob,r.algorithm),mesh)
            workload()
            samples = Float64[]
            for _ in 1:5
                GC.gc()
                push!(samples, @elapsed workload())
            end
            elapsed_ms = 1000median(samples)
        end
        steps = length(sol.t)-1
        @printf(io,"%s,%s,%.17g,%d,%d,%.17g,%.17g,%.17g,%.17g,%.8g\n",
                name,r.label,r.setting,steps,length(mesh),native,err,mesh[idx],abs(last(values)-last(refs)),elapsed_ms)
    end
end

function run_common_grid()
    linear = CaputoODEProblem((u,p,t)->1-u,0.0,0.6,20.0)
    a,b,c = (-0.5-0.5im), complex(-1.15,-0.64*0.39), 0.39^2/2
    finance = CaputoODEProblem((u,p,t)->a+b*u+c*u^2,0.0+0.0im,0.75,20.0)
    setprecision(1024) do
        pade = diagonal_pade(riccati_coefficients(96),40)
        output = isempty(ARGS) ? joinpath(get(ENV, "CAPUTO_RESULTS_DIR", joinpath(pwd(), "paper-results")),"common-grid.csv") : only(ARGS)
        open(output,"w") do io
            println(io,"problem,method,setting,steps,common_nodes,own_error,common_error,max_time,terminal_error,solve_reconstruct_ms_at_target")
            compare(io,"linear",linear,1/gamma(1.6),t->t==0 ? 0.0 : 1-mittleff(0.6,-t^0.6))
            compare(io,"riccati",finance,abs(a*b)/gamma(1.75),t->ComplexF64(evaluate(pade,BigFloat(t)^BigFloat(0.75))))
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_common_grid()
end
