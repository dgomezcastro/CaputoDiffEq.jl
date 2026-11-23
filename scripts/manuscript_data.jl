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
        if T == "20"
            for file in ("finance-trajectories.csv","trajectory-reference.csv","reference-finance.csv")
                cp(joinpath(output,file),joinpath(results,file);force=true)
            end
        end
    end
    run_experiment("linear_work_precision.jl",results)
    short_references = ("CAPUTO_SHORT_REFERENCES"=>scratch,)
    run_experiment("short_horizon_adaptive.jl",results; settings=short_references)
    run_experiment("geometric_asian_ode.jl",asian)
    run_experiment("transform_work_precision.jl",results; settings=short_references)
    factors = joinpath(scratch,"factors")
    run_experiment("weak_markovian_horizons.jl",factors)
    cp(joinpath(factors,"horizon-diagnostic.csv"),joinpath(figure_runs,"horizon-diagnostic.csv");force=true)
end

run_experiment("geometric_asian_price_convergence.jl",asian)
run_experiment("european_price_convergence.jl",joinpath(results,"european"))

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
