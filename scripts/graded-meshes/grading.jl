# Grading tests at the PC threshold (Table 2):
#   julia --project=. scripts/graded-meshes/grading.jl [OUTPUT_DIR]
using CaputoDiffEq, SpecialFunctions, MittagLeffler

function write_rows(directory, filename, rows)
    open(joinpath(directory, filename), "w") do io
        println(io, join(keys(first(rows)), ','))
        for row in rows
            println(io, join(values(row), ','))
        end
    end
end

function relaxation(alpha, T)
    CaputoODEProblem((u, p, t) -> 1-u, 0.0, alpha, T)
end

# Factor out z for small arguments to retain the digits in 1-E_alpha(-z).
function relaxation_reference(alpha)
    a = [(-1)^(k-1)/gamma(1+k*alpha) for k in 1:20]
    return function(t)
        z = t^alpha
        z < 0.1 && return z*evalpoly(z, a)
        return 1-mittleff(alpha, -z)
    end
end

module RiccatiCheck
include(joinpath(@__DIR__, "..", "shared", "european_riccati_pade.jl"))
end

function riccati_reference()
    pade = RiccatiCheck.diagonal_pade(RiccatiCheck.riccati_coefficients(80), 40)
    alpha = BigFloat(3)/4
    return t -> ComplexF64(RiccatiCheck.evaluate(pade, BigFloat(t)^alpha))
end

function riccati_problem()
    f(u,p,t) = -0.5*(1+im) + (-1.15-0.64*0.39im)*u + (0.39^2/2)*u^2
    return CaputoODEProblem(f, 0.0im, 0.75, 20.0)
end

function grading_experiment(dir, finance_ref)
    rows = NamedTuple[]
    finance = riccati_problem()
    cases = (("linear", "AB1", relaxation(0.4, 1.0)), ("linear", "PC", relaxation(0.4, 1.0)),
             ("linear", "PC", relaxation(0.6, 20.0)), ("riccati", "PC", finance))
    for (problem, scheme, prob) in cases
        alpha, T = prob.α, prob.T
        ref = problem == "linear" ? relaxation_reference(alpha) : finance_ref
        threshold = scheme == "PC" ? (1+alpha)/(2alpha) : 1/(2alpha)
        for N in (128, 256, 512, 1024, 2048)
            for r in (1.0, threshold, 2threshold)
                times = T .* (collect(0:N) ./ N).^r
                alg = scheme == "PC" ? PredictorCorrector(times) : ExplicitEuler(times)
                sol = solve(prob, alg)
                errors = abs.(sol.u .- ref.(sol.t))
                nodal, index = findmax(errors)
                push!(rows, (; problem, alpha, T, scheme, r, N, t1=times[2], first=errors[2],
                              nodal, argmax_time=times[index], terminal=errors[end]))
            end
        end
    end
    write_rows(dir, "grading.csv", rows)
end

# The weighted exact derivative for D^alpha u=1+u, u(0)=0, equals
# E_{alpha,alpha}(t^alpha). The degree-100 series on 0<=z<=1 has
# first omitted coefficient 1/Gamma(102*alpha), below 1e-47 here.
function derivative_experiment(dir)
    rows = NamedTuple[]
    alpha, T = 0.4, 1.0
    d = [1/gamma((k+1)*alpha) for k in 0:100]
    for (name, forcing) in (("constant", (u,p,t)->1.0), ("growth", (u,p,t)->1+u))
        prob = CaputoODEProblem(forcing, 0.0, alpha, T)
        for N in (128, 256, 512, 1024, 2048)
            sol = solve(prob, ExplicitEuler(T/N))
            singular = sol.t.^alpha ./ gamma(1+alpha)
            slopes = diff(sol.u) ./ diff(sol.t)
            remainder_slopes = diff(sol.u .- singular) ./ diff(sol.t)
            early = zeros(2)
            away = zeros(2)
            for i in 1:N
                for theta in (0.0, 0.25, 0.5, 0.75, 1.0)
                    # At cell ends use the one-sided slope from the current cell.
                    t = (1-theta)*sol.t[i] + theta*sol.t[i+1]
                    weighted_exact = name == "constant" ? d[1] : evalpoly(t^alpha, d)
                    weight = t^(1-alpha)
                    errors = [abs(weight*slopes[i] - weighted_exact),
                              abs(weight*remainder_slopes[i] + d[1] - weighted_exact)]
                    i <= 4 && (early .= max.(early, errors))
                    sol.t[i] >= T/4 && (away .= max.(away, errors))
                end
            end
            push!(rows, (; alpha, T, forcing=name, N, early_plain=early[1],
                          early_corrected=early[2], away_plain=away[1], away_corrected=away[2]))
        end
    end
    write_rows(dir, "derivative.csv", rows)
end

# Stable power differences for the jump representation of the AB1 history.
power_increment(x, h, alpha) = iszero(x) ? h^alpha : x^alpha * expm1(alpha*log1p(h/x))

function ab1_bound(prob, ref, scale, L, mu, startup)
    alpha, T = prob.α, prob.T
    mass = 1/gamma(1+alpha)
    stability = mittleff(alpha, L*T^alpha)*mass*T^alpha
    alg = ExplicitEulerAdaptative(α=alpha, ε=scale, dtmax=sqrt(scale), initial_indicator=startup)
    sol = solve(prob, alg)
    g = [prob.f(u, nothing, t) for (u,t) in zip(sol.u,sol.t)]
    jumps = vcat(g[1], diff(g))
    defect = 0.0
    sample_error = 0.0
    state_bound = 0.0
    max_g = 0.0
    for i in 1:(length(sol.t)-1)
        h = sol.t[i+1]-sol.t[i]
        V = mass*sum(abs(jumps[j])*power_increment(sol.t[i]-sol.t[j], h, alpha) for j in 1:i)
        max_g = max(max_g, abs(g[i]))
        increment_bound = min(V, 2max_g*mass*h^alpha)
        state_bound = max(state_bound, abs(sol.u[i])+increment_bound)
        defect = max(defect, L*increment_bound)
        for theta in 0:1/8:1
            t = (1-theta)*sol.t[i] + theta*sol.t[i+1]
            v = mass*sum(jumps[j]*(t-sol.t[j])^alpha for j in 1:i)
            sample_error = max(sample_error, abs(v-ref(t)))
            theta == 1 && @assert isapprox(v, sol.u[i+1]; atol=1e-12)
        end
    end
    bound = stability*defect
    dissipative_bound = defect/mu
    @assert min(bound,dissipative_bound) >= sample_error > 0
    (; alpha, T, scale, N=length(sol.t)-1, state_bound, bound, sample_error, ratio=bound/sample_error,
     dissipative_bound, dissipative_ratio=dissipative_bound/sample_error)
end

function effectivity_experiment(dir, finance_ref)
    rows = NamedTuple[]
    finance = riccati_problem()
    linear = relaxation(0.6, 1.0)
    b = -1.15-0.64*0.39im
    for (problem, prob, ref, L, mu, startup) in
        (("linear",linear,relaxation_reference(linear.α),1.0,1.0,1/gamma(1+linear.α)),
         ("riccati",finance,finance_ref,abs(b)+0.39^2,1.15-0.39^2,
          abs(b*(1+im)/2)/gamma(1+finance.α)))
        for scale in 2.0 .^ (-4:-1:-8)
            result = ab1_bound(prob, ref, scale, L, mu, startup)
            problem == "riccati" && @assert result.state_bound < 1
            push!(rows, (; problem, result...))
        end
    end
    write_rows(dir, "ab1-bound.csv", rows)
end

function main()
    dir = isempty(ARGS) ? joinpath(get(ENV, "CAPUTO_RESULTS_DIR", joinpath(pwd(), "paper-results")), "graded-validation") : only(ARGS)
    mkpath(dir)
    setprecision(1024) do
        finance_ref = riccati_reference()
        grading_experiment(dir, finance_ref)
        derivative_experiment(dir)
        effectivity_experiment(dir, finance_ref)
    end
end
if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
