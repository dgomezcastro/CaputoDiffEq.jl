export PredictorCorrector

"""
    PredictorCorrector(dt)
    PredictorCorrector(grid::AbstractVector)

AB1-AM2 fractional Adams predictor-corrector (Diethelm, Ford and Freed,
2002), extended by exact product-integration weights to nonuniform grids.
The AB1 predictor is substituted only into the new endpoint of the AM2
corrector. Its coefficient is `h^α / gamma(α + 2)` on the last interval.

A scalar `dt` stops exactly at `T`, shortening the last step if needed.
A prescribed grid must start at zero, be strictly increasing and end at `T`.
Both predictor and corrector retain the original initial value `u0`.
"""
struct PredictorCorrector{Mesh} <: CaputoOrdinaryDiffEqAlgorithm
    dt::Mesh
    function PredictorCorrector(dt::Union{Real,AbstractVector})
        dt isa Real && _validate_step(dt)
        mesh = dt isa AbstractVector ? copy(dt) : dt
        new{typeof(mesh)}(mesh)
    end
end

solve(prob::CaputoODEProblem, alg::PredictorCorrector) = _solve_adams(prob, alg.dt, true)
