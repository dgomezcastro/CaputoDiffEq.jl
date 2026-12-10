# Run every driver behind the manuscript's figures and tables:
#
#   julia --startup-file=no --project=. scripts/run_all.jl RESULTS_DIR SETTINGS_DIR
#
# RESULTS_DIR receives the raw outputs, in the layout of the manuscript's
# figures/reproducibility folder. SETTINGS_DIR is that archived folder. The
# relaxation timings measure its settings again, and the call-price errors
# use its refined reference prices, so neither has to be recomputed. Each
# driver runs in its own single-threaded Julia process, so its warm-up and
# timing protocol are those of running it directly. Python 3 with NumPy and
# SciPy runs the two independent checks.
length(ARGS) == 2 || error("Usage: run_all.jl RESULTS_DIR SETTINGS_DIR")
results, settings = abspath.(ARGS)
project = dirname(Base.active_project())

function run_driver(file, arguments...; environment = ())
    script = joinpath(@__DIR__, file)
    command = `$(Base.julia_cmd()) --threads=1 --startup-file=no --project=$project $script $arguments`
    run(addenv(command, environment...))
end
run_python(file, arguments...) = run(`python3 $(joinpath(@__DIR__, file)) $arguments`)

# Graded PC references of the European Riccati equation at the three horizons,
# with the work-precision observations used for the graded orders.
figure_runs = mkpath(joinpath(results, "figure-runs"))
mktempdir() do scratch
    for T in ("0.1", "1", "20")
        output = joinpath(scratch, "T" * T)
        run_driver("european-reference/reference_trajectories.jl", output;
                   environment = ("CAPUTO_FINAL_TIME" => T,))
        cp(joinpath(output, "benchmark-data.csv"), joinpath(figure_runs, "benchmark-T$T.csv"); force = true)
        destination = T == "20" ? results : mkpath(joinpath(results, "short-horizon-benchmarks", "T" * T))
        for file in ("reference-finance.csv", "run-metadata.txt")
            cp(joinpath(output, file), joinpath(destination, file); force = true)
        end
    end

    # Weak-Markovian kernels at three horizons (Appendix E).
    factors = joinpath(scratch, "factors")
    run_driver("weak-markovian/kernel_horizons.jl", factors)
    cp(joinpath(factors, "horizon-diagnostic.csv"), joinpath(figure_runs, "horizon-diagnostic.csv"); force = true)
    checks = mkpath(joinpath(results, "weak-markovian-horizons"))
    for file in ("reference-checks.csv", "solver-checks.csv", "time-refinement.csv", "run-metadata.txt")
        cp(joinpath(factors, file), joinpath(checks, file); force = true)
    end
end
reference_environment = ("CAPUTO_RESULTS_DIR" => results,)
run_driver("european-reference/pade_bound.jl"; environment = reference_environment)

# Geometric Asian Padé reference and ODE checks (Appendix D).
run_driver("asian-reference/asian_reference.jl", joinpath(results, "geometric-asian"))

# Matched weak-Markovian time steps (Table 5).
run_driver("weak-markovian/factor_time.jl", joinpath(results, "factor-time-validation.csv");
           environment = reference_environment)

# Relaxation (Figures 1 and 2, Table 1).
run_driver("relaxation/relaxation_work.jl", results, settings)
run_driver("relaxation/oscillatory_trajectories.jl", results)

# Graded meshes (Table 2 and Figure 5).
run_driver("graded-meshes/grading.jl", joinpath(results, "graded-validation"))
run_python("graded-meshes/step_reductions.py", joinpath(results, "graded-validation", "step-reductions.csv"))

# PC acceptance test (Table 3).
open(joinpath(results, "pc-acceptance.csv"), "w") do io
    script = joinpath(@__DIR__, "pc-acceptance", "acceptance_runs.jl")
    run(pipeline(`$(Base.julia_cmd()) --startup-file=no --project=$project $script`; stdout = io))
end

# Trajectory errors on a common grid (Table 4). This replaces the Asian
# common-grid file written above by the Asian reference driver.
run_driver("common-grid/common_grid_work.jl", results)

# European and geometric Asian call prices (Figures 3 and 4).
prices = mkpath(joinpath(results, "call-prices"))
run_driver("call-prices/european_call.jl", joinpath(prices, "european"))
run_driver("call-prices/price_convergence.jl", joinpath(prices, "geometric-asian"))
run_driver("call-prices/price_timings.jl", prices)
refinement = joinpath(prices, "reference-refinement.csv")
cp(joinpath(settings, "call-prices", "reference-refinement.csv"), refinement; force = true)
run_python("call-prices/reference_refinement.py", refinement, "--max-steps", "262144", "--apply")

run_python("build_tables.py", results)
