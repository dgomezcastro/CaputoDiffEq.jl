# A continuous, piecewise linear reconstruction with the known t^alpha startup
# term removed/restored. This prevents a reference-grid first-cell artifact.
function reference_function(sol, alpha, leading)
    remainder = sol.u .- leading .* sol.t .^ alpha
    return function (t)
        t <= sol.t[1] && return sol.u[1]
        t >= sol.t[end] && return sol.u[end]
        j = searchsortedlast(sol.t, t)
        theta = (t - sol.t[j]) / (sol.t[j+1] - sol.t[j])
        (1-theta)*remainder[j] + theta*remainder[j+1] + leading*t^alpha
    end
end
