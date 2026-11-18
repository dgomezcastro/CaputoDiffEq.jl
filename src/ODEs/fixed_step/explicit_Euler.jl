export ExplicitEuler

"""
    ExplicitEuler(dt)
    ExplicitEuler(grid::AbstractVector)

The AB1 fractional Adams method: interpolate `f` by its left endpoint value
on every interval of the full history. A scalar `dt` gives a uniform mesh
with a shortened last step when necessary; a prescribed grid must start
at zero, be strictly increasing, and end at the problem's `T`.

The solution includes the initial value `u0` at every step. The method's
convergence order depends on the initial singularity and the chosen mesh.
"""
struct ExplicitEuler{Mesh} <: CaputoOrdinaryDiffEqAlgorithm
    dt::Mesh
    function ExplicitEuler(dt::Union{Real,AbstractVector})
        dt isa Real && _validate_step(dt)
        mesh = dt isa AbstractVector ? copy(dt) : dt
        new{typeof(mesh)}(mesh)
    end
end

solve(prob::CaputoODEProblem, alg::ExplicitEuler) = _solve_adams(prob, alg.dt, false)
