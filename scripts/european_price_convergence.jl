# Work and precision for the European call with the same inputs as the Asian call.
include("geometric_asian_price_convergence.jl")

function european_problem(T, w, model=ASIAN)
    p = merge(model, (; a=(w^2-w)/2, b=model.rho*model.nu*w-model.kappa))
    rhs(u, p, t) = p.a + p.b*u + (p.nu*u)^2/2
    return CaputoODEProblem(rhs, 0.0im, model.alpha, T, p)
end

european_moment(prob, sol, w) = rough_heston_moment(prob, sol, w, prob.T)
european_startup(w) = abs((w^2-w)/2 * (ASIAN.rho*ASIAN.nu*w-ASIAN.kappa)) / gamma(1+ASIAN.alpha)
const EUROPEAN_CALL = (; name="european", problem=european_problem, moment=european_moment,
                       known_forward=true, startup=european_startup)

function check_black_scholes(dir)
    model = merge(ASIAN, (; nu=0.0, theta=ASIAN.v0))
    sd = sqrt(model.v0 * MATURITY)
    d1 = (log(model.spot/STRIKE) + (model.rate+model.v0/2)*MATURITY) / sd
    cdf(x) = erfc(-x/sqrt(2))/2
    exact = model.spot*cdf(d1) - STRIKE*exp(-model.rate*MATURITY)*cdf(d1-sd)
    order, cutoff, steps = 20, 64, 64
    plan = call_quadrature(order, cutoff, EUROPEAN_CALL; model)
    alg = PredictorCorrector(MATURITY/steps)
    value = call_value(plan, _ -> alg)
    error = abs(value.call-exact)
    @assert error < 1e-10
    write_asian_csv(dir, "black-scholes.csv", [(; T=MATURITY, K=STRIKE, variance=model.v0,
                    rate=model.rate, steps, order, cutoff, call=value.call, exact, error)])
end

if abspath(PROGRAM_FILE) == @__FILE__
    dir = isempty(ARGS) ? joinpath(get(ENV, "CAPUTO_RESULTS_DIR", joinpath(pwd(), "paper-results")), "european") : only(ARGS)
    price_convergence(dir, EUROPEAN_CALL)
    check_black_scholes(dir)
end
