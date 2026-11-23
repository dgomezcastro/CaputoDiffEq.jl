# julia --project=. scripts/short_horizon_adaptive.jl /path/to/Overleaf/figures/reproducibility
using CaputoDiffEq, LinearAlgebra, SpecialFunctions

module ForcedRelaxation
include("forced_relaxation.jl")
end
module AsianTransform
include("geometric_asian_ode.jl")
end
include("riccati_interpolation.jl")

function european_benchmark(T, root)
    xi, rho, nu, kappa = 1.0, -0.64, 0.39, 1.15
    rhs(u,p,t) = -(xi^2+im*xi)/2 + (im*rho*nu*xi-kappa)*u + nu^2*u^2/2
    prob = CaputoODEProblem(rhs,0.0+0.0im,0.75,T)
    leading = rhs(prob.u0,nothing,0.0)/gamma(prob.α+1)
    q0 = abs((im*rho*nu*xi-kappa)*rhs(prob.u0,nothing,0.0))/gamma(prob.α+1)
    file = if T == 20
        joinpath(root,"reference-finance.csv")
    else
        horizon = T == 0.1 ? "0.1" : "1"
        refs = get(ENV,"CAPUTO_SHORT_REFERENCES",joinpath(root,"short-horizon-benchmarks"))
        joinpath(refs,"T"*horizon,"reference-finance.csv")
    end
    times, values = ForcedRelaxation.BenchmarkMeshes.reference_nodes(file)
    @assert length(times) == 65537 && first(times) == 0 && last(times) == T
    ref = reference_function((;t=times,u=values),prob.α,leading)
    return prob, q0, ref
end

function asian_benchmark(T)
    prob = AsianTransform.asian_problem(T,1.0im)
    coefficients = AsianTransform.asian_coefficients(T,192)
    pade = AsianTransform.MeshExperiments.diagonal_pade(coefficients,96)
    ref(t) = ComplexF64(AsianTransform.MeshExperiments.evaluate(pade,sqrt(sqrt(BigFloat(t)))))
    return prob, 0.0, ref
end

function observation(problem, prob, method, constructor, q0, reference, scale, cap)
    alg = constructor(; α=prob.α, ε=scale, dtmax=cap, n_max=200_000, initial_indicator=q0)
    sol, elapsed = ForcedRelaxation.measured_solve(prob,alg,3)
    h = diff(sol.t)
    # Allow for the subtraction of two rounded node times in the observed step.
    at_cap(step) = isfinite(cap) && isapprox(step,cap; atol=16eps(prob.T),rtol=0)
    errors = [abs(u-reference(t)) for (t,u) in zip(sol.t,sol.u)]
    return (; problem, T=prob.T, method, setting=scale, steps=length(h),
              nodal_error=maximum(errors), terminal_error=last(errors),
              median_seconds=elapsed, cap, hfirst=first(h), hmax=maximum(h),
              steps_at_cap=count(at_cap,h))
end

function adaptive_sweep!(benchmark, sensitivity, problem, prob, q0, reference)
    cache = Dict{Float64,typeof(prob.u0)}()
    reference_at(t) = get!(() -> reference(t),cache,t)
    for (method,constructor) in (("AB1 adaptive",ExplicitEulerAdaptive),
                                ("PC adaptive",PredictorCorrectorAdaptive))
        k = 4
        while true
            scale = 2.0^-k
            cap = min(1.0,prob.T)*sqrt(scale)
            measured = observation(problem,prob,method,constructor,q0,reference_at,scale,cap)
            push!(benchmark,measured)
            if k <= 8
                for (rule,comparison_cap) in (("absolute",sqrt(scale)),("uncapped",Inf))
                    comparison = cap == comparison_cap ? measured :
                        observation(problem,prob,method,constructor,q0,reference_at,scale,comparison_cap)
                    push!(sensitivity,(; cap_rule=rule, comparison...))
                end
            end
            measured.steps >= 512 && break
            k += 1
        end
    end
end

function short_horizon_adaptive(root)
    output = mkpath(joinpath(root,"adaptive-short"))
    sensitivity = NamedTuple[]
    for (T, suffix) in ((0.1,"0.1"),(1.0,"1"))
        benchmark = NamedTuple[]
        prob = CaputoODEProblem(ForcedRelaxation.forcing,0.0,ForcedRelaxation.ALPHA,T)
        adaptive_sweep!(benchmark,sensitivity,"forced",prob,ForcedRelaxation.startup(),
                        ForcedRelaxation.reference)
        adaptive_sweep!(benchmark,sensitivity,"riccati",european_benchmark(T,root)...)
        adaptive_sweep!(benchmark,sensitivity,"asian",asian_benchmark(T)...)
        AsianTransform.write_asian_csv(output,"benchmark-T"*suffix*".csv",benchmark)
    end
    AsianTransform.write_asian_csv(output,"cap-sensitivity.csv",sensitivity)
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("Pass the manuscript figures/reproducibility directory")
    BLAS.set_num_threads(1)
    setprecision(1024) do
        short_horizon_adaptive(abspath(only(ARGS)))
    end
end
