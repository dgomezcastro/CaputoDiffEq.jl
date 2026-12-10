# Padé reference and ODE checks for the geometric Asian transform at zeta=i:
#   julia --project=. scripts/asian-reference/asian_reference.jl [OUTPUT_DIR]
include(joinpath(@__DIR__, "..", "shared", "rough_heston.jl"))
module MeshExperiments
include(joinpath(@__DIR__, "..", "shared", "mesh_comparison.jl"))
end
module FactorExperiments
include(joinpath(@__DIR__, "..", "weak-markovian", "factor_time.jl"))
end
using LinearAlgebra, Statistics

# Coefficient of x^(n+3) in I^(3/4) F, with x=t^(1/4).
function asian_coefficients(T, degree)
    z = im / BigFloat(T)
    kappa, rho, nu = (parse(BigFloat,string(v)) for v in (ASIAN.kappa, ASIAN.rho, ASIAN.nu))
    d = zeros(typeof(z), degree+1)
    for n in 0:degree-3
        forcing = (n == 4 ? -z/2 : zero(z)) + (n == 8 ? z^2/2 : zero(z))
        mixed = n >= 4 ? rho*nu*z*d[n-4+1] : zero(z)
        square = sum(d[j+1]*d[n-j+1] for j in 0:n)
        power = BigFloat(n)/4
        d[n+4] = gamma(1+power)/gamma(1+power+big"0.75") *
                 (forcing-kappa*d[n+1]+mixed+nu^2*square/2)
    end
    return d
end

# Figure 2 protocol, with prescribed grids capped at 1024 intervals.
function transform_convergence(dir, prob, reference)
    rows = NamedTuple[]
    ref_at_nodes = Dict{Float64,ComplexF64}()
    for config in MeshExperiments.configurations(prob, 0.0)
        config.setting > 1024 && continue
        sol = solve(prob, config.algorithm)
        @assert last(sol.t) == prob.T
        times = Float64[]
        for _ in 1:3
            GC.gc()
            push!(times, @elapsed solve(prob, config.algorithm))
        end
        errors = [abs(u - get!(() -> reference(t), ref_at_nodes, t)) for (t,u) in zip(sol.t, sol.u)]
        method = replace(config.label, "Factors " => "Weak-Markovian ")
        push!(rows, (; problem="asian", T=prob.T, zeta_real=0, zeta_imag=1, w=0, method,
                     setting=config.setting, steps=length(sol.t)-1, nodal_error=maximum(errors),
                     terminal_error=last(errors), median_seconds=median(times)))
    end
    horizon = prob.T == 0.1 ? "0.1" : string(Int(prob.T))
    write_asian_csv(dir, "transform-T" * horizon * ".csv", rows)
end

function ode_experiments(dir)
    mkpath(dir)
    BLAS.set_num_threads(1)
    refs, kernels, grading = NamedTuple[], NamedTuple[], NamedTuple[]
    for T in (0.1,1.0,20.0)
        prob = asian_problem(T,1.0im)
        d = asian_coefficients(T,192)
        low = MeshExperiments.diagonal_pade(d,80)
        high = MeshExperiments.diagonal_pade(d,96)
        value(approx,t) = MeshExperiments.evaluate(approx,sqrt(sqrt(BigFloat(t))))
        reference(t) = ComplexF64(value(high,t))
        transform_convergence(dir, prob, reference)
        uniform = solve(prob,PredictorCorrector(T/16384))
        grid = uniform.t[1:16:end]
        sampled = reference.(grid)
        pade_change = maximum(t->abs(value(high,t)-value(low,t)),grid)
        pc_error = maximum(abs.(uniform.u[1:16:end] .- sampled))
        @assert pade_change < 1e-10 && pc_error < 1e-7
        push!(refs,(; T, nodes=length(grid), pade_change=Float64(pade_change), pc_error,
                      terminal_real=real(sampled[end]), terminal_imag=imag(sampled[end])))

        for rule in (:fixed,:practical)
            kernel = rule == :fixed ? WeakLocalApproximationBB2023(prob.α,3,7) :
                     WeakLocalApproximationBB2023(prob.α,21; T,rule=:practical,optimize_zero=true)
            sol = solve(prob,WeakLocal(kernel,CaputoDiffEq.IMEXEuler(T/1024)))
            mass = T^prob.α/gamma(1+prob.α)
            discrepancy, _ = quadgk(0.0,1.0;rtol=3e-10,atol=2e-13) do x
                abs(mass-CaputoDiffEq.kernel(kernel,T*x^(1/prob.α))*T/prob.α*x^(1/prob.α-1))
            end
            push!(kernels,(; T, rule, factors=length_of_basis(kernel), relative_l1=discrepancy/mass,
                            nodal=maximum(abs.(sol.u .- reference.(sol.t)))))
        end
        T == 20 || continue
        for n in (1024,2048), r in (1.0,7/6,7/3)
            mesh = r == 1 ? T/n : T .* ((0:n)./n).^r
            sol = solve(prob,PredictorCorrector(mesh))
            errors = abs.(sol.u .- reference.(sol.t))
            push!(grading,(; n, r, first_node=errors[2], nodal=maximum(errors), terminal=last(errors)))
        end
        open(joinpath(dir,"common-grid.csv"),"w") do io
            println(io,"problem,method,setting,steps,common_nodes,own_error,common_error,max_time,terminal_error,solve_reconstruct_ms_at_target")
            eps = 2.0^-8
            uncapped = (;label="PC uncapped",setting=eps,algorithm=PredictorCorrectorAdaptative(;
                        α=prob.α, ε=eps, dtmax=Inf, initial_indicator=0.0))
            MeshExperiments.compare(io,"asian",prob,0.0,reference;extra=(uncapped,))
        end
        df(u,p,t) = p.rho*p.nu*p.slope*t-p.kappa+p.nu^2*u
        FactorExperiments.compare_factors((("asian",prob,df,sampled),),joinpath(dir,"factor-time.csv"))
    end
    write_asian_csv(dir,"reference-checks.csv",refs)
    write_asian_csv(dir,"kernels.csv",kernels)
    write_asian_csv(dir,"grading.csv",grading)
end

if abspath(PROGRAM_FILE) == @__FILE__
    dir = isempty(ARGS) ? joinpath(get(ENV, "CAPUTO_RESULTS_DIR", joinpath(pwd(), "paper-results")),"geometric-asian") : only(ARGS)
    setprecision(1024) do
        ode_experiments(dir)
    end
end
