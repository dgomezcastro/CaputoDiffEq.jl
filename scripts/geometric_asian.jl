# Fixed-strike geometric Asian prices. Run with the archived CaputoDiffEq project.
using CaputoDiffEq, QuadGK, SpecialFunctions

const ASIAN = (alpha=0.75, kappa=1.15, theta=0.348, nu=0.39, rho=-0.64,
               v0=0.09, rate=0.05, spot=100.0)
const STRIKES = 80.0:5.0:120.0

function asian_rhs(u, p, t)
    z = p.slope*t
    return (z^2-z)/2 + (p.rho*p.nu*z-p.kappa)*u + (p.nu*u)^2/2
end

function asian_problem(T, zeta, model=ASIAN)
    p = merge(model, (; slope=zeta/T))
    CaputoODEProblem(asian_rhs, 0.0im, p.alpha, T, p)
end

# Moment of (G_T/S0)^zeta. Integrate V0*F + kappa*theta*u in time.
function asian_moment(T, zeta, steps, model)
    prob = asian_problem(T, zeta, model)
    sol = solve(prob, PredictorCorrector(T/steps))
    return asian_moment(prob, sol, zeta)
end

asian_moment(prob, sol, zeta) = rough_heston_moment(prob, sol, zeta, prob.T/2)

function rough_heston_moment(prob, sol, exponent, drift_time)
    model = prob.p
    integrand(i) = model.v0*prob.f(sol.u[i], prob.p, sol.t[i]) +
                   model.kappa*model.theta*sol.u[i]
    total = zero(ComplexF64)
    previous = integrand(1)
    for i in 2:length(sol.t)
        current = integrand(i)
        total += (current+previous)*(sol.t[i]-sol.t[i-1])/2
        previous = current
    end
    return exp(exponent*model.rate*drift_time + total)
end

# The same transform samples price all strikes. The half-moment contour
# gives E[min(G_T,K)] without a singular integrand at frequency zero.
function asian_prices(T, steps, order, cutoff, model=ASIAN)
    ispow2(cutoff) || error("Fourier cutoff must be a positive power of two")
    edges = [0; 2 .^ (0:trailing_zeros(cutoff))]
    log_strikes = log.(STRIKES ./ model.spot)
    integral = zeros(length(STRIKES))
    for (lo, hi) in zip(edges, Iterators.drop(edges,1))
        frequencies, weights = gauss(order, lo, hi)
        for (v, weight) in zip(frequencies, weights)
            moment = asian_moment(T, 0.5+im*v, steps, model)
            for j in eachindex(integral)
                integral[j] += weight*real(cis(-v*log_strikes[j])*moment)/(0.25+v^2)
            end
        end
    end
    discount = exp(-model.rate*T)
    forward = model.spot*real(asian_moment(T, 1, steps, model))
    minimum_payoff = sqrt.(model.spot .* STRIKES) .* integral ./ pi
    calls = discount .* (forward .- minimum_payoff)
    puts = discount .* (STRIKES .- minimum_payoff)
    @assert all(>(0), calls) && all(<(0), diff(calls))
    @assert all(>(0), puts) && all(>(0), diff(puts))
    return [(; T, K, steps, order, cutoff, forward, call, put)
            for (K,call,put) in zip(STRIKES,calls,puts)]
end

function write_asian_csv(dir, file, rows)
    open(joinpath(dir,file), "w") do io
        println(io, join(keys(first(rows)), ','))
        for row in rows
            println(io, join(values(row), ','))
        end
    end
end

function price_experiments(dir)
    mkpath(dir)
    rows = NamedTuple[]
    for T in (0.5, 1.0, 2.0)
        for n in (256, 512, 1024, 2048, 4096)
            append!(rows, asian_prices(T, n, 12, 128))
        end
        append!(rows, asian_prices(T, 4096, 20, 128))
        append!(rows, asian_prices(T, 4096, 20, 256))
    end
    write_asian_csv(dir, "prices.csv", rows)

    # With constant variance log(G_T) is Gaussian. This checks the time
    # integration, moment normalization, inversion, strike and discounting.
    model = merge(ASIAN, (; theta=ASIAN.v0, nu=0.0))
    T = 1.0
    log_mean = log(model.spot) + (model.rate-model.v0/2)*T/2
    log_sd = sqrt(model.v0*T/3)
    forward = exp(log_mean+log_sd^2/2)
    cdf(x) = erfc(-x/sqrt(2))/2
    checks = map(asian_prices(T, 4096, 20, 256, model)) do row
        d = (log_mean-log(row.K))/log_sd
        call_exact = exp(-model.rate*T)*(forward*cdf(d+log_sd)-row.K*cdf(d))
        put_exact = exp(-model.rate*T)*(row.K*cdf(-d)-forward*cdf(-d-log_sd))
        @assert max(abs(row.call-call_exact),abs(row.put-put_exact)) < 1e-6
        (; row..., call_exact, put_exact)
    end
    write_asian_csv(dir, "constant-variance.csv", checks)
end

if abspath(PROGRAM_FILE) == @__FILE__
    price_experiments(isempty(ARGS) ? joinpath(get(ENV, "CAPUTO_RESULTS_DIR", joinpath(pwd(), "paper-results")), "geometric-asian") : only(ARGS))
end
