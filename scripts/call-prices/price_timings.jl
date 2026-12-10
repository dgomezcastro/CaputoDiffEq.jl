# Time each pricing setting in a fresh single-threaded Julia process.
include(joinpath(@__DIR__, "european_call.jl"))
using LinearAlgebra

# Each interval counted here surrounds only the public ODE solve. The outer
# clock also includes moment integration, the Fourier sum and discounting.
function timed_call_value(plan, algorithm)
    solve_ns = UInt64(0)
    intervals = 0
    payoff = plan.forward
    t0 = time_ns()
    for (zeta, weight, prob) in plan.samples
        alg = algorithm(zeta)
        start = time_ns()
        sol = solve(prob, alg)
        solve_ns += time_ns() - start
        @assert last(sol.t) == plan.T
        intervals += length(sol.t) - 1
        payoff += real(weight * plan.contract.moment(prob, sol, zeta))
    end
    call = plan.discount * payoff
    full_ns = time_ns() - t0
    isfinite(call) || throw(DomainError(call, "nonfinite call price"))
    return (; call, intervals, solve_ns, full_ns)
end

function time_setting(io, plan, method, setting, algorithm)
    prefix = (plan.contract.name, plan.T, method, setting, length(plan.samples))
    try
        timed_call_value(plan, algorithm)
    catch e
        if !(e isa DomainError || (e isa ErrorException &&
            (startswith(e.msg, "adaptive step underflow") || occursin("reached n_max=",e.msg))))
            rethrow()
        end
        println(io, join((prefix...,0,"failed warmup",NaN,NaN,NaN,NaN), ','))
        flush(io)
        return
    end
    for sample in 1:3
        GC.gc()
        value = timed_call_value(plan, algorithm)
        println(io, join((prefix...,sample,"ok",value.call,value.intervals,value.solve_ns,value.full_ns), ','))
    end
    flush(io)
end

function time_call_prices(root)
    BLAS.set_num_threads(1)
    for (contract, dir) in ((EUROPEAN_CALL,"european"), (ASIAN_CALL,"geometric-asian")), T in PRICE_MATURITIES
        order, cutoff = 12, price_cutoff(T, contract)
        plan = call_quadrature(order, cutoff, contract; T)
        output = mkpath(price_directory(joinpath(root,dir),T))
        open(joinpath(output,"price-timings.csv"), "w") do io
            println(io,"problem,T,method,setting,transforms,repeat,status,call,total_steps,solve_ns,pricing_ns")
            for (name, fixed, adaptive, power) in (("AB1",ExplicitEuler,ExplicitEulerAdaptive,1/ASIAN.alpha),
                                                   ("PC",PredictorCorrector,PredictorCorrectorAdaptive,(1+ASIAN.alpha)/ASIAN.alpha))
                for n in (32,64,128,256)
                    for (kind,mesh) in (("uniform",T/n),("graded",T.*((0:n)./n).^power))
                        alg = fixed(mesh)
                        time_setting(io,plan,name*" "*kind,n,_ -> alg)
                    end
                end
                for k in 3:7
                    delta = 2.0^-k
                    algorithm(zeta) = adaptive(; α=ASIAN.alpha, ε=delta*(1+abs(zeta)),
                        dtmax=min(T,1)*sqrt(delta)/4, n_max=20_000,
                        initial_indicator=contract.startup(zeta))
                    time_setting(io,plan,name*" adaptive",delta,algorithm)
                end
            end
            each_pc_extension(plan) do method, n, alg, _
                time_setting(io, plan, method, n, _ -> alg)
            end
            for target in (21,255)
                kernel = WeakLocalApproximationBB2023(ASIAN.alpha, target; T, rule=:practical)
                method = "Weak-Markovian " * string(length_of_basis(kernel))
                for n in 2 .^ (5:16)
                    alg = WeakLocal(kernel, CaputoDiffEq.IMEXEuler(T/n))
                    time_setting(io, plan, method, n, _ -> alg)
                end
            end
        end
        println("Completed ",contract.name," T=",T)
        flush(stdout)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    Threads.nthreads() == 1 || error("Run price_timings.jl with --threads=1")
    root = only(ARGS)
    time_call_prices(root)
    run(`python3 $(joinpath(@__DIR__, "merge_price_timings.py")) $root`)
end
