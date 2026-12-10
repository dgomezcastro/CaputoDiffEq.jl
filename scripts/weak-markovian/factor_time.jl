# Matched time steps for the weak-Markovian factors (Table 5):
#   julia --project=. scripts/weak-markovian/factor_time.jl [OUTPUT_CSV]
using CaputoDiffEq, OrdinaryDiffEq, LinearAlgebra, SpecialFunctions, MittagLeffler
using Printf
import SciMLBase

const HORIZON = 20.0
const SAMPLE_INTERVALS = 1024
const GRID = collect(range(0.0, HORIZON, length=SAMPLE_INTERVALS+1))
const TARGET_ERROR = 1e-7
const OUTPUT = isempty(ARGS) ? joinpath(get(ENV, "CAPUTO_RESULTS_DIR", joinpath(pwd(), "paper-results")), "factor-time-validation.csv") : only(ARGS)

linear(u, p, t) = 1 - u
linear_du(u,p,t) = -1.0
riccati(u, p, t) = -(1 + im)/2 + (-1.15 - 0.64*0.39im)*u + (0.39^2/2)*u^2
riccati_du(u,p,t) = -1.15 - 0.64*0.39im + 0.39^2*u

# Same subtraction and restoration of the leading term as european-reference/reference_trajectories.jl.
function riccati_reference()
    times = Float64[]
    values = ComplexF64[]
    remainder = ComplexF64[]
    leading = riccati(0im, nothing, 0.0)/gamma(1.75)
    for row in Iterators.drop(eachline(joinpath(get(ENV, "CAPUTO_RESULTS_DIR", joinpath(pwd(), "paper-results")), "reference-finance.csv")), 1)
        t, re, im_part = parse.(Float64, split(row, ','))
        push!(times, t)
        push!(values, complex(re, im_part))
        push!(remainder, values[end] - leading*t^0.75)
    end
    return map(GRID) do t
        t == first(times) && return first(values)
        t == last(times) && return last(values)
        i = min(searchsortedlast(times, t), length(times)-1)
        theta = (t-times[i])/(times[i+1]-times[i])
        (1-theta)*remainder[i] + theta*remainder[i+1] + leading*t^0.75
    end
end

# Independent stiff factor solution using the weighted variables and exact
# Jacobian of kernel_horizons.jl, evaluated at the common sample times.
function factor_reference(problem, df, c, rates)
    rhs(y, p, t) = -rates .* y .+ c .* problem.f(problem.u0+sum(y), p, t)
    jac(y, p, t) = c * transpose(fill(df(problem.u0+sum(y),p,t), length(c))) - Diagonal(rates)
    ode = ODEProblem(ODEFunction(rhs; jac), zeros(typeof(problem.u0), length(c)),
                     (0.0, HORIZON), problem.p)
    sol = OrdinaryDiffEq.solve(ode, Rodas5(autodiff=false); reltol=1e-11, abstol=1e-13,
                               saveat=GRID, save_everystep=false, maxiters=10^7)
    SciMLBase.successful_retcode(sol) && sol.t == GRID || error("Factor reference solve failed")
    return [problem.u0+sum(y) for y in sol.u]
end

# phi_1(-x) and phi_2(-x) for x >= 0; the series avoids subtracting nearly
# equal numbers in the second weight and also gives the zero-rate limit.
function etd_weights(x)
    if x < 1e-4
        return evalpoly(x, (1.0, -1/2, 1/6, -1/24, 1/120)),
               evalpoly(x, (1/2, -1/6, 1/24, -1/120, 1/720))
    end
    phi1 = -expm1(-x)/x
    return phi1, (1-phi1)/x
end

function exponential_pc(problem, c, rates, nsteps)
    h = HORIZON/nsteps
    stride = nsteps ÷ SAMPLE_INTERVALS
    @assert nsteps == stride*SAMPLE_INTERVALS
    x = h .* rates
    decay = exp.(-x)
    phi = etd_weights.(x)
    first_weight = h .* c .* first.(phi)
    second_weight = h .* c .* last.(phi)
    y = zeros(typeof(problem.u0), length(c))
    predicted = similar(y)
    values = fill(problem.u0, length(GRID))
    u = problem.u0
    for n in 1:nsteps
        g = problem.f(u, problem.p, (n-1)*h)
        @. predicted = decay*y + first_weight*g
        g_predict = problem.f(problem.u0+sum(predicted), problem.p, n*h)
        @. y = predicted + second_weight*(g_predict-g)
        u = problem.u0 + sum(y)
        if n % stride == 0
            values[1+n÷stride] = u
        end
    end
    return values
end

function compare_factors(specs, output)
    rows = NamedTuple[]
    for (name, problem, df, fractional) in specs, target in (21, 63, 127, 255)
        kernel = WeakLocalApproximationBB2023(problem.α, target; T=HORIZON, rule=:practical, optimize_zero=true)
        c, rates = weights(kernel)
        factor = factor_reference(problem, df, c, rates)
        kernel_error = maximum(abs.(factor .- fractional))
        record(method, steps, values) = begin
            time_error = maximum(abs.(values .- factor))
            total_error = maximum(abs.(values .- fractional))
            push!(rows, (; problem=name, target, factors=length(c), method, steps,
                         evaluation_nodes=length(GRID), kernel_error, time_error, total_error))
            return time_error
        end
        imex = CaputoDiffEq.solve(problem, WeakLocal(kernel, CaputoDiffEq.IMEXEuler(HORIZON/SAMPLE_INTERVALS)))
        @assert imex.t == GRID
        record("IMEX", SAMPLE_INTERVALS, imex.u)
        steps = SAMPLE_INTERVALS
        while true
            values = exponential_pc(problem, c, rates, steps)
            time_error = record("ETD2", steps, values)
            isfinite(time_error) || error("Nonfinite ETD2 error")
            time_error <= TARGET_ERROR && break
            steps *= 2
            steps <= 2^22 || error("Matched time-error threshold not reached")
        end
        @printf("%s target %d: %d steps, e_h=%.4e, e=%.4e\n",
            name, target, steps, last(rows).time_error, last(rows).total_error)
        flush(stdout)
    end
    open(output, "w") do io
        println(io, join(keys(first(rows)), ','))
        for row in rows
            println(io, join(row, ','))
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1)
    linear_ref = [iszero(t) ? 0.0 : 1-mittleff(0.6, -t^0.6) for t in GRID]
    specs = (("linear", CaputoODEProblem(linear, 0.0, 0.6, HORIZON), linear_du, linear_ref),
             ("riccati", CaputoODEProblem(riccati, 0.0im, 0.75, HORIZON), riccati_du, riccati_reference()))
    compare_factors(specs, OUTPUT)
end
