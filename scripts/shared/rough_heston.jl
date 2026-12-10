# Rough Heston model of the manuscript: the Riccati equation of the geometric
# Asian transform, the moment integral shared with the European transform,
# and a CSV writer used by the pricing and reference drivers.
using CaputoDiffEq, QuadGK, SpecialFunctions

const ASIAN = (alpha=0.75, kappa=1.15, theta=0.348, nu=0.39, rho=-0.64,
               v0=0.09, rate=0.05, spot=100.0)

function asian_rhs(u, p, t)
    z = p.slope*t
    return (z^2-z)/2 + (p.rho*p.nu*z-p.kappa)*u + (p.nu*u)^2/2
end

function asian_problem(T, zeta, model=ASIAN)
    p = merge(model, (; slope=zeta/T))
    CaputoODEProblem(asian_rhs, 0.0im, p.alpha, T, p)
end

# Moment of (G_T/S0)^zeta. Integrate V0*F + kappa*theta*u in time.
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

function write_asian_csv(dir, file, rows)
    open(joinpath(dir,file), "w") do io
        println(io, join(keys(first(rows)), ','))
        for row in rows
            println(io, join(values(row), ','))
        end
    end
end
