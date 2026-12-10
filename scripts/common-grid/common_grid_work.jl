# Common-grid trajectory comparison at T=20 for relaxation and for the
# European and geometric Asian Riccati equations.
#
#   julia --threads=1 --startup-file=no --project=. scripts/common-grid/common_grid_work.jl OUTPUT_DIR
#
# The configurations, references and reconstruction come from the shared
# scripts. After one warm-up, each solver meeting the error target is timed
# three times and the arithmetic mean is reported, as for the other timings
# in the manuscript.
using CaputoDiffEq
include(joinpath(@__DIR__, "..", "asian-reference", "asian_reference.jl"))
using LinearAlgebra, MittagLeffler, Printf, SpecialFunctions, Statistics

const COMMON_GRID_HEADER = "problem,method,setting,steps,common_nodes,own_error,common_error,max_time,terminal_error,solve_reconstruct_ms_at_target"
const COMMON_GRID_TARGET = 1e-3

"""Warm up once, then time three complete solves with their reconstruction."""
function measure_reconstruction(prob, algorithm, mesh)
    workload() = MeshExperiments.reconstruct(solve(prob, algorithm), mesh)
    workload()
    return ntuple(3) do _
        GC.gc()
        1000 * @elapsed workload()
    end
end

"""Errors on the union of all solver nodes, as in MeshExperiments.compare."""
function compare_with_mean_times(io, trials, name, prob, q0, ref; extra=())
    rows = MeshExperiments.configurations(prob, q0)
    append!(rows, extra)
    if name == "riccati"
        capped = only(r for r in rows if r.label == "PC adaptive" && r.setting == 2.0^-8)
        count = length(solve(prob, capped.algorithm).t) - 1
        push!(rows, MeshExperiments.uncapped_match(prob, q0, count))
    end
    sols = [solve(prob, r.algorithm) for r in rows]
    mesh = sort!(unique!(reduce(vcat, (s.t for s in sols))))
    refs = ref.(mesh)
    @assert all(s -> s.t[1] == 0 && s.t[end] == prob.T && all(>(0), diff(s.t)), sols)
    for (r, sol) in zip(rows, sols)
        values = MeshExperiments.reconstruct(sol, mesh)
        err, idx = findmax(abs.(values .- refs))
        native = maximum(abs.(sol.u .- refs[searchsortedfirst.(Ref(mesh), sol.t)]))
        @assert err >= native && MeshExperiments.reconstruct(sol, sol.t) == sol.u
        steps = length(sol.t) - 1
        mean_ms = NaN
        if err <= COMMON_GRID_TARGET
            samples = measure_reconstruction(prob, r.algorithm, mesh)
            mean_ms = mean(samples)
            @printf(trials, "%s,%s,%.17g,%d,%.8g,%.8g,%.8g,%.8g\n",
                    name, r.label, r.setting, steps, samples..., mean_ms)
        end
        @printf(io, "%s,%s,%.17g,%d,%d,%.17g,%.17g,%.17g,%.17g,%.8g\n",
                name, r.label, r.setting, steps, length(mesh), native, err, mesh[idx],
                abs(last(values) - last(refs)), mean_ms)
    end
end

function common_grid_work(root)
    T = 20.0
    linear = CaputoODEProblem((u, p, t) -> 1 - u, 0.0, 0.6, T)
    a, b, c = (-0.5 - 0.5im), complex(-1.15, -0.64 * 0.39), 0.39^2 / 2
    european = CaputoODEProblem((u, p, t) -> a + b * u + c * u^2, 0.0 + 0.0im, 0.75, T)
    asian = asian_problem(T, 1.0im)
    mkpath(joinpath(root, "geometric-asian"))
    setprecision(1024) do
        pade = MeshExperiments.diagonal_pade(MeshExperiments.riccati_coefficients(96), 40)
        asian_pade = MeshExperiments.diagonal_pade(asian_coefficients(T, 192), 96)
        asian_reference(t) = ComplexF64(MeshExperiments.evaluate(asian_pade, sqrt(sqrt(BigFloat(t)))))
        open(joinpath(root, "common-grid-timing-trials.csv"), "w") do trials
            println(trials, "problem,method,setting,steps,ms_1,ms_2,ms_3,mean_ms")
            open(joinpath(root, "common-grid.csv"), "w") do io
                println(io, COMMON_GRID_HEADER)
                compare_with_mean_times(io, trials, "linear", linear, 1 / gamma(1.6),
                                        t -> t == 0 ? 0.0 : 1 - mittleff(0.6, -t^0.6))
                compare_with_mean_times(io, trials, "riccati", european, abs(a * b) / gamma(1.75),
                                        t -> ComplexF64(MeshExperiments.evaluate(pade, BigFloat(t)^BigFloat(0.75))))
            end
            open(joinpath(root, "geometric-asian", "common-grid.csv"), "w") do io
                println(io, COMMON_GRID_HEADER)
                eps = 2.0^-8
                uncapped = (; label="PC uncapped", setting=eps,
                            algorithm=PredictorCorrectorAdaptative(; α=asian.α, ε=eps, dtmax=Inf,
                                                                   initial_indicator=0.0))
                compare_with_mean_times(io, trials, "asian", asian, 0.0, asian_reference;
                                        extra=(uncapped,))
            end
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("Usage: common_grid_work.jl OUTPUT_DIR")
    Threads.nthreads() == 1 || error("Use --threads=1 to reproduce the timings")
    BLAS.set_num_threads(1)
    common_grid_work(abspath(only(ARGS)))
end
