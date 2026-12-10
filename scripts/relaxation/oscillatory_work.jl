# Included by relaxation_work.jl. The forcing and reference follow the half-order
# Volterra equation in the manuscript. All reference work is outside the timer.
function oscillatory_load(t)
    x = (t - 10) / (1 / 40)
    return 4x * (1 - x^2) / (1 + x^2)^2
end

oscillatory_forcing(u, p, t) = oscillatory_load(t) - u

function oscillatory_reference(t)
    iszero(t) && return 0.0
    breaks = [0.0, sqrt(t)]
    for offset in (-8, -2, 0, 2, 8)
        phase_time = 10 + (1 / 40) * offset
        0 < phase_time < t && push!(breaks, sqrt(t - phase_time))
    end
    return first(quadgk(sort!(breaks)...; rtol=2e-12, atol=2e-14) do y
        2 * (1 / sqrt(pi) - y * erfcx(y)) * oscillatory_load(t - y^2)
    end)
end

function oscillatory_algorithm(prob, method, setting, kernels)
    if endswith(method, "adaptive")
        algorithm = method == "PC adaptive" ? PredictorCorrectorAdaptive : ExplicitEulerAdaptive
        return algorithm(; α=prob.α, ε=setting, dtmax=min(1.0, prob.T) * sqrt(setting),
                         initial_indicator=abs(oscillatory_load(0.0)) / gamma(1 + prob.α),
                         n_max=200_000)
    end

    n = Int(setting)
    step = prob.T / n
    step * n < prob.T && (step = nextfloat(step))
    if haskey(kernels, method)
        return WeakLocal(kernels[method], CaputoDiffEq.IMEXEuler(step))
    end

    algorithm = startswith(method, "PC") ? PredictorCorrector : ExplicitEuler
    endswith(method, "uniform") && return algorithm(step)
    grades = Dict("AB1 graded" => 2.0, "PC threshold" => 1.5, "PC graded" => 3.0)
    return algorithm(prob.T .* ((0:n) ./ n) .^ grades[method])
end

function oscillatory_settings(path)
    lines = readlines(path)
    columns = Dict(field => i for (i, field) in enumerate(split(first(lines), ',')))
    settings = Dict{String,Vector{Float64}}()
    ratios = Dict{String,Float64}()
    for line in Iterators.drop(lines, 1)
        fields = split(line, ',')
        method = String(fields[columns["method"]])
        push!(get!(settings, method, Float64[]), parse(Float64, fields[columns["setting"]]))
        ratio = fields[columns["kernel_ratio"]]
        isempty(ratio) || (ratios[method] = parse(Float64, ratio))
    end
    # The first threshold run uses the stronger grade's archived resolutions.
    get!(() -> copy(settings["PC graded"]), settings, "PC threshold")
    return settings, ratios
end

function oscillatory_inputs(horizons, settings_dir)
    archived = Dict(T => oscillatory_settings(joinpath(settings_dir, "forced-work", "benchmark-T$suffix.csv"))
                    for (T, suffix) in horizons)
    open(joinpath(settings_dir, "forced-work", "timing-trials.csv")) do io
        columns = Dict(field => i for (i, field) in enumerate(split(readline(io), ',')))
        for line in eachline(io)
            fields = split(line, ',')
            T = parse(Float64, fields[columns["T"]])
            method = String(fields[columns["method"]])
            setting = parse(Float64, fields[columns["setting"]])
            settings, _ = archived[T]
            push!(get!(settings, method, Float64[]), setting)
        end
    end
    for (settings, _) in values(archived), seeds in values(settings)
        unique!(seeds)
    end
    return archived
end

function oscillatory_work(root, settings_dir)
    dir = mkpath(joinpath(root, "forced-work"))
    methods = ("AB1 uniform", "AB1 graded", "PC uniform", "PC threshold", "PC graded",
               "AB1 adaptive", "PC adaptive", "Weak-Markovian 21", "Weak-Markovian 253")
    horizons = ((0.1, "0.1"), (1.0, "1"), (20.0, "20"))
    archived = oscillatory_inputs(horizons, settings_dir)
    open(joinpath(dir, "timing-trials.csv"), "w") do timings
        println(timings, "T,method,setting,steps,seconds_1,seconds_2,seconds_3,mean_seconds,plotted")
        for (T, suffix) in horizons
            name = "benchmark-T$suffix.csv"
            settings, ratios = archived[T]
            kernels = Dict(method => WeakLocalApproximationJaber2019(0.5,
                           parse(Int, last(split(method))), T, ratio) for (method, ratio) in ratios)
            prob = CaputoODEProblem(oscillatory_forcing, 0.0, 0.5, T)
            references = Dict{Float64,Float64}()
            open(joinpath(dir, name), "w") do io
                println(io, "problem,T,alpha,method,setting,steps,nodal_error,terminal_error,mean_seconds,cap,kernel_ratio")
                for method in methods
                    adaptive = endswith(method, "adaptive")
                    observations = Dict{Float64,NamedTuple}()
                    seconds_by_setting = Dict{Float64,Float64}()
                    function observe(setting)
                        haskey(observations, setting) && return observations[setting].seconds
                        algorithm = oscillatory_algorithm(prob, method, setting, kernels)
                        sol, samples, seconds = measure_relaxation(prob, algorithm)
                        steps = length(sol.t) - 1
                        @assert last(sol.t) == T && all(>(0), diff(sol.t))
                        @assert adaptive || steps == round(Int, setting)
                        errors = (abs(u - get!(() -> oscillatory_reference(t), references, t))
                                  for (u, t) in zip(sol.u, sol.t))
                        nodal = maximum(errors)
                        terminal = abs(last(sol.u) - references[T])
                        cap = adaptive ? min(1.0, T) * sqrt(setting) : ""
                        ratio = get(ratios, method, "")
                        observations[setting] = (; steps, nodal, terminal, cap, ratio, seconds, samples)
                        seconds_by_setting[setting] = seconds
                        return seconds
                    end

                    foreach(observe, settings[method])
                    cover_budget!(observe, seconds_by_setting, adaptive)
                    ordered = sort(collect(keys(observations)); rev=adaptive)
                    for setting in ordered
                        row = observations[setting]
                        selected = row.seconds <= 0.1
                        if selected
                            println(io, join(("forced", T, prob.α, method, setting, row.steps, row.nodal,
                                              row.terminal, row.seconds, row.cap, row.ratio), ','))
                        end
                        println(timings, join((T, method, setting, row.steps, row.samples...,
                                               row.seconds, Int(selected)), ','))
                    end
                    flush(io)
                    flush(timings)
                    @printf("Forced T=%g %-18s %3d settings\n", T, method, length(ordered))
                    flush(stdout)
                end
            end
        end
    end
end
