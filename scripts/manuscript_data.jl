# From the package checkout:
# julia --project=. scripts/manuscript_data.jl /path/to/Overleaf/figures/reproducibility
# Each benchmark runs in its own process so its warm-up and timing protocol
# are identical to running the individual driver directly.
length(ARGS) == 1 || error("Pass the path to the manuscript's figures/reproducibility directory")
results = abspath(only(ARGS))
figure_runs = mkpath(joinpath(results,"figure-runs"))
project = dirname(Base.active_project())

function run_experiment(file, output; settings=())
    script = joinpath(@__DIR__,file)
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$project $script $output`
    run(addenv(cmd, settings...))
end

asian = joinpath(results,"geometric-asian")
mktempdir() do scratch
    for T in ("0.1","1","20")
        output = joinpath(scratch,"T"*T)
        run_experiment("paper_figures.jl",output; settings=("CAPUTO_FINAL_TIME"=>T,))
        cp(joinpath(output,"benchmark-data.csv"),joinpath(figure_runs,"benchmark-T"*T*".csv");force=true)
        reference_dir = T == "20" ? results : mkpath(joinpath(results,"short-horizon-benchmarks","T"*T))
        for file in ("reference-finance.csv", "run-metadata.txt")
            cp(joinpath(output,file),joinpath(reference_dir,file);force=true)
        end
    end
    run_experiment("linear_work_precision.jl",results)
    run_experiment("geometric_asian_ode.jl",asian)
    factors = joinpath(scratch,"factors")
    run_experiment("weak_markovian_horizons.jl",factors)
    cp(joinpath(factors,"horizon-diagnostic.csv"),joinpath(figure_runs,"horizon-diagnostic.csv");force=true)
    checks = mkpath(joinpath(results,"weak-markovian-horizons"))
    for file in ("reference-checks.csv", "solver-checks.csv", "time-refinement.csv", "run-metadata.txt")
        cp(joinpath(factors,file),joinpath(checks,file);force=true)
    end
end

prices = joinpath(results,"call-prices")
run_experiment("european_price_convergence.jl",joinpath(prices,"european"))
run_experiment("geometric_asian_price_convergence.jl",joinpath(prices,"geometric-asian"))
run(`$(Base.julia_cmd()) --threads=1 --startup-file=no --project=$project $(joinpath(@__DIR__, "pricing_timings.jl")) $prices`)

# The comparison tables also use the previously published relaxation and
# European validation protocols. The factor study reads the fine T=20 reference.
run_experiment("graded_validation.jl",joinpath(results,"graded-validation"))
run_experiment("common_grid.jl",joinpath(results,"common-grid.csv"))
run_experiment("forced_relaxation.jl",results)
run_experiment("forced_work_precision.jl",results)
run_experiment("factor_time_validation.jl",joinpath(results,"factor-time-validation.csv");
               settings=("CAPUTO_RESULTS_DIR"=>results,))

certificate = joinpath(@__DIR__,"check_adaptive_pc.jl")
open(joinpath(results,"certified-pc.csv"),"w") do io
    run(pipeline(`$(Base.julia_cmd()) --startup-file=no --project=$project $certificate`; stdout=io))
end
run(`python3 $(joinpath(@__DIR__,"manuscript_tables.py")) $results`)
