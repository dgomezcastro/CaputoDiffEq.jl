# Compare legacy and practical weak-Markovian kernels across three horizons.
# Run from the repository root:
#   julia --project=. scripts/weak_markovian_horizons.jl [output-directory]
# Regenerate all Riccati references (32768/65536 graded steps by default,
# coarse count set by CAPUTO_REFERENCE_N); no external data are read.
using CaputoDiffEq, OrdinaryDiffEq, SpecialFunctions, MittagLeffler
using LinearAlgebra, QuadGK, SHA, Dates, Printf
import SciMLBase
ENV["GKSwstype"]="100"
using Plots

const OUT=abspath(isempty(ARGS) ? joinpath(@__DIR__,"paper-horizons") : ARGS[1])
mkpath(OUT)
const TIME_STEPS=1024
# Same reference resolution as scripts/paper_figures.jl.
const COARSE_REFERENCE_STEPS=parse(Int,get(ENV,"CAPUTO_REFERENCE_N","32768"))
const FINE_REFERENCE_STEPS=2COARSE_REFERENCE_STEPS
COARSE_REFERENCE_STEPS>=1024 || error("CAPUTO_REFERENCE_N must be at least 1024")
const PRIMARY_RTOL,PRIMARY_ATOL=1e-11,1e-13
const TIGHT_RTOL,TIGHT_ATOL=1e-13,1e-15
const ALTERNATE_RTOL,ALTERNATE_ATOL=1e-12,1e-14
const PARAMS=(rho=-0.64,nu=0.39,kappa=1.15,xi=1.0)
linear_f(u,p,t)=p-u
linear_du(u,p,t)=-one(u)
riccati_f(u,p,t)=-(p.xi^2+im*p.xi)/2+(im*p.rho*p.nu*p.xi-p.kappa)*u+p.nu^2*u^2/2
riccati_du(u,p,t)=(im*p.rho*p.nu*p.xi-p.kappa)+p.nu^2*u
linear_reference(t)=t==0 ? 0.0 : 1-mittleff(0.6,-t^0.6)
function reference_function(ts,us)
    lead=riccati_f(0im,PARAMS,0.0)/gamma(1.75)
    rem=us.-lead.*ts.^0.75
    t->begin
        t<=ts[1] && return us[1]
        t>=ts[end] && return us[end]
        j=searchsortedlast(ts,t)
        theta=(t-ts[j])/(ts[j+1]-ts[j])
        (1-theta)*rem[j]+theta*rem[j+1]+lead*t^0.75
    end
end

function finance_reference(T)
    filename="reference-finance-T$(T).csv"
    println("Regenerating Riccati references T=$T");flush(stdout)
    prob=CaputoODEProblem(riccati_f,0im,0.75,T,PARAMS)
    grading=(1+prob.α)/prob.α
    grid(N)=T.*(collect(0:N)./N).^grading
    coarse=solve(prob,PredictorCorrector(grid(COARSE_REFERENCE_STEPS)))
    fine=solve(prob,PredictorCorrector(grid(FINE_REFERENCE_STEPS)))
    coarse_reference=reference_function(coarse.t,coarse.u)
    difference=maximum(abs.(fine.u.-coarse_reference.(fine.t)))
    ts,us=fine.t,fine.u
    coarse_steps,fine_steps=COARSE_REFERENCE_STEPS,FINE_REFERENCE_STEPS
    origin="regenerated with recorded package source"
    length(ts)==fine_steps+1 && first(ts)==0 && last(ts)==T && all(>(0),diff(ts)) ||
        error("Invalid Riccati reference grid for T=$T")
    coarse_steps==COARSE_REFERENCE_STEPS && fine_steps==FINE_REFERENCE_STEPS ||
        error("Expected $COARSE_REFERENCE_STEPS/$FINE_REFERENCE_STEPS-step reference checks for T=$T")
    all(isfinite,us) && isfinite(difference) && difference>=0 || error("Nonfinite Riccati reference")
    outputpath=joinpath(OUT,filename)
    open(outputpath,"w") do io
        println(io,"t,real,imag")
        for (t,u) in zip(ts,us)
            println(io,join((t,real(u),imag(u)),','))
        end
    end
    push!(REFS,(horizon=T,coarse_steps=coarse_steps,fine_steps=fine_steps,
        maximum_refinement_difference=difference,origin=origin,
        reference_sha256=bytes2hex(sha256(read(outputpath)))))
    return reference_function(ts,us),difference
end
function source_digest()
    src=dirname(pathof(CaputoDiffEq))
    files=sort([joinpath(root,f) for (root,_,names) in walkdir(src) for f in names if endswith(f,".jl")])
    buffer=IOBuffer()
    for path in files
        write(buffer,relpath(path,dirname(src)),UInt8(0),read(path),UInt8(0))
    end
    bytes2hex(sha256(take!(buffer)))
end
const SOURCE_HASH=source_digest()
function kernel_l1(k,T)
    mass=T^k.α/gamma(k.α+1)
    quadgk(0.0,1.0;rtol=3e-10,atol=2e-13) do x
        t=T*x^(1/k.α)
        abs(mass-kernel(k,t)*T/k.α*x^(1/k.α-1))
    end
end
integral_kernel(c,r,t)=sum(cn*(rn==0 ? t : -expm1(-rn*t)/rn) for (cn,rn) in zip(c,r))
function weighted_reference(prob,k,df,ts;reltol=PRIMARY_RTOL,abstol=PRIMARY_ATOL,
                            algorithm=Rodas5(autodiff=false))
    c,r=weights(k)
    f=(y,p,t)->-r.*y .+ c.*prob.f(prob.u0+sum(y),p,t)
    jac=(y,p,t)->c*transpose(fill(df(prob.u0+sum(y),p,t),length(c)))-Diagonal(r)
    fun=ODEFunction(f;jac)
    ode=ODEProblem(fun,zeros(typeof(prob.u0),length(c)),(0.0,prob.T),prob.p)
    sol=OrdinaryDiffEq.solve(ode,algorithm;reltol,abstol,saveat=ts,save_everystep=false,maxiters=10^7)
    SciMLBase.successful_retcode(sol) || error("weighted factor solve failed: $(sol.retcode)")
    sol.t==ts || error("weighted-factor save grid mismatch")
    return [prob.u0+sum(y) for y in sol.u],sol.destats.naccept,sol.destats.nreject
end
function spectral_reference(k,ts)
    # Diagnostic only. Large rate ranges can corrupt this Float64 decomposition
    # even when every computed eigenvalue remains positive.
    c,r=weights(k)
    rootc=sqrt.(c)
    eig=eigen(Symmetric(Diagonal(r)+rootc*rootc'))
    coeff=(eig.vectors'*rootc).^2
    values=[sum(coeff.*(-expm1.(-eig.values.*t))./eig.values) for t in ts]
    return values,minimum(eig.values)
end
const ROWS=NamedTuple[]
const CHECKS=NamedTuple[]
const REFS=NamedTuple[]
const TIME_REFINEMENT=NamedTuple[]
csv_field(value)=value isa AbstractString ? "\""*replace(value,"\""=>"\"\"")*"\"" : string(value)
function write_csv(path,rows)
    open(path,"w") do io
        println(io,join(keys(first(rows)),','))
        for row in rows
            println(io,join(csv_field.(collect(values(row))),','))
        end
    end
end

function plot_horizon_errors(rows)
    selected=filter(row->row.rule=="practical" && row.target_positive in (21,255),rows)
    metrics=((:imex_total_error,"total",:solid,:circle),
             (:finite_factor_error,"kernel effect",:dash,:square),
             (:imex_time_error,"time error",:dot,:diamond))
    errors=[getproperty(row,key) for row in selected for (key,_,_,_) in metrics]
    all(>(0),errors) || error("Logarithmic error plots require positive errors")
    bounds=(0.7minimum(errors),1.5maximum(errors))
    panels=Any[]
    for (problem,title) in (("linear","Linear relaxation (α = 0.6)"),
                           ("riccati","Riccati (α = 0.75)"))
        panel=plot(;title,xscale=:log10,yscale=:log10,
            xticks=([0.1,1.0,20.0],["0.1","1","20"]),xlims=(0.08,25.0),ylims=bounds,
            xlabel="Final time T",ylabel="Maximum absolute error",
            legend=:outerbottom,legend_columns=2,legendfontsize=12,
            guidefontsize=15,tickfontsize=13,titlefontsize=16,
            fontfamily="sans-serif",gridalpha=0.22)
        for (target,colour) in ((21,:royalblue),(255,:darkorange))
            subset=sort(filter(row->row.problem==problem && row.target_positive==target,selected);by=row->row.T)
            counts=unique(row.factors for row in subset)
            length(subset)==3 && length(counts)==1 || error("Unexpected main-figure configurations")
            for (key,metric,linestyle,marker) in metrics
                plot!(panel,[row.T for row in subset],[getproperty(row,key) for row in subset];
                    label="M=$(only(counts)): $metric",color=colour,markercolor=colour,linestyle,marker,
                    linewidth=2,markersize=4,markerstrokewidth=0)
            end
        end
        push!(panels,panel)
    end
    figure=plot(panels...;layout=(1,2),size=(1100,630),dpi=160,
        left_margin=5Plots.mm,bottom_margin=7Plots.mm)
    savefig(figure,joinpath(OUT,"weak_markovian_horizons.pdf"))
    open(joinpath(OUT,"figure-caption.txt"),"w") do io
        println(io,"Practical weak-Markovian approximation across T = 0.1, 1, and 20, comparing positive-node targets 21 and 255: actual factors 22/257 for alpha=0.6 and 21/253 for alpha=0.75.")
        println(io,"Both use the public IMEX Euler solver with 1024 uniform steps. Solid curves show total error; dashed curves show the effect of the finite-factor kernel approximation, using an independent accurately solved factor ODE; dotted curves show IMEX time-discretisation error against that same factor solution.")
        println(io,"All errors are absolute maxima on the same 1025 nodes for each horizon, with complex modulus for Riccati values. These direct differences are not additive scalar error components; cancellation can make total error smaller than either component.")
        println(io,"The linear reference is the Mittag-Leffler formula. The Riccati reference uses $FINE_REFERENCE_STEPS graded predictor-corrector steps and a $COARSE_REFERENCE_STEPS-step refinement check. Solver and reference checks are empirical, not certified bounds. Intermediate factor budgets and fourfold IMEX time refinement are supplementary checks, archived separately; the higher-factor curves are not claimed to be fully converged.")
    end
end

for T in (0.1,1.0,20.0)
    uniform=collect(range(0.0,T,length=TIME_STEPS+1))
    dense=sort!(unique!(vcat(uniform,T.*(collect(0:2048)./2048).^3)))
    indices=[searchsortedfirst(dense,t) for t in uniform]
    finance_ref,refinement_difference=finance_reference(T)
    for (name,prob,df,reference) in
        (("linear",CaputoODEProblem(linear_f,0.0,0.6,T,1.0),linear_du,linear_reference),
         ("riccati",CaputoODEProblem(riccati_f,0im,0.75,T,PARAMS),riccati_du,finance_ref))
        refdense=reference.(dense)
        refuniform=refdense[indices]
        configurations=[("legacy",21),("practical",21),("practical",127),("practical",255)]
        T==20.0 && append!(configurations,[("practical",63)])
        for (rule,N) in configurations
            k=rule=="legacy" ? WeakLocalApproximationBB2023(prob.α,3,N÷3) :
                WeakLocalApproximationBB2023(prob.α,N;T,rule=:practical,optimize_zero=true)
            c,r=weights(k)
            println("Starting ",(name,T,rule,N,length(c))," maxrate=",maximum(r));flush(stdout)
            l1,qerr=kernel_l1(k,T)
            runtime=@elapsed begin
                factor,naccept,nreject=weighted_reference(prob,k,df,dense)
            end
            imex=solve(prob,WeakLocal(k,CaputoDiffEq.IMEXEuler(T/TIME_STEPS)))
            maximum(abs.(imex.t.-uniform))<=8eps(T) || error("IMEX comparison-grid mismatch")
            factor_uniform=factor[indices]
            total=maximum(abs.(imex.u.-refuniform))
            effect=maximum(abs.(factor_uniform.-refuniform))
            timeerror=maximum(abs.(imex.u.-factor_uniform))
            exactmass=T^prob.α/gamma(prob.α+1)
            row=(problem=name,alpha=prob.α,T=T,rule=rule,target_positive=N,target_N=k.target_N,
                m=k.m,n=k.n,actual_positive=k.m*k.n,factors=length(c),
                kernel_l1=l1,kernel_l1_relative=l1/exactmass,quadrature_estimate=qerr,
                zero_weight=c[1],zero_mode_mass=c[1]*T,minimum_weight=minimum(c),maxrate=maximum(r),
                mass_error=integral_kernel(c,r,T)-exactmass,
                time_steps=TIME_STEPS,step=T/TIME_STEPS,exact_kernel_mass=exactmass,
                approximate_kernel_mass=integral_kernel(c,r,T),
                constant_forcing_max_error=maximum(abs(integral_kernel(c,r,t)-t^prob.α/gamma(prob.α+1)) for t in dense),
                finite_factor_error=effect,finite_factor_dense_error=maximum(abs.(factor.-refdense)),
                finite_factor_terminal_error=abs(factor[end]-refdense[end]),
                imex_time_error=timeerror,imex_total_error=total,
                imex_terminal_error=abs(imex.u[end]-refuniform[end]),
                weighted_steps=naccept,weighted_rejections=nreject,diagnostic_seconds=runtime,
                riccati_reference_refinement=name=="riccati" ? refinement_difference : 0.0)
            push!(ROWS,row)
            if rule=="practical" && N==255
                # Compare time refinement on the same 1025 nodes, so sampling
                # does not change between the two step counts. Also retain the
                # finer solve's own-node total error separately.
                refined=solve(prob,WeakLocal(k,CaputoDiffEq.IMEXEuler(T/(4TIME_STEPS))))
                restricted=refined.u[1:4:end]
                maximum(abs.(refined.t[1:4:end].-uniform))<=8eps(T) || error("Refined IMEX grid mismatch")
                for (steps,refinement_values,own_error) in
                    ((TIME_STEPS,imex.u,total),
                     (4TIME_STEPS,restricted,maximum(abs.(refined.u.-reference.(refined.t)))))
                    push!(TIME_REFINEMENT,(problem=name,T=T,target_positive=N,factors=length(c),
                        steps=steps,comparison_nodes=TIME_STEPS+1,
                        finite_factor_error=effect,
                        imex_time_error=maximum(abs.(refinement_values.-factor_uniform)),
                        imex_total_error=maximum(abs.(refinement_values.-refuniform)),
                        imex_own_node_total_error=own_error))
                end
                write_csv(joinpath(OUT,"time-refinement.csv"),TIME_REFINEMENT)
            end
            @printf("%-7s T=%4g %-9s target=%3d factors=%3d L1=%.5g kernel=%.5g time=%.5g total=%.5g accepted=%d\n",
                name,T,rule,N,length(c),l1,effect,timeerror,total,naccept);flush(stdout)
            if rule=="practical" || N==21
                tight,_,_=weighted_reference(prob,k,df,dense;reltol=TIGHT_RTOL,abstol=TIGHT_ATOL)
                disagreement=maximum(abs.(tight.-factor))
                push!(CHECKS,(problem=name,T=T,rule=rule,target_positive=N,
                    comparison="weighted tolerance refinement",maximum_difference=disagreement,minimum_eigenvalue=NaN))
                println("  weighted tolerance difference=",disagreement);flush(stdout)
                if name=="linear" && rule=="practical"
                    spectral,eigmin=spectral_reference(k,dense)
                    sdifference=maximum(abs.(spectral.-tight))
                    push!(CHECKS,(problem=name,T=T,rule=rule,target_positive=N,
                        comparison="Float64 symmetric spectral",maximum_difference=sdifference,minimum_eigenvalue=eigmin))
                    println("  spectral difference=",sdifference," eigmin=",eigmin);flush(stdout)
                end
                if N in (21,127,255)
                    alternate,_,_=weighted_reference(prob,k,df,dense;reltol=ALTERNATE_RTOL,abstol=ALTERNATE_ATOL,
                        algorithm=Rodas4P(autodiff=false))
                    push!(CHECKS,(problem=name,T=T,rule=rule,target_positive=N,
                        comparison="weighted Rodas4P versus tight Rodas5",maximum_difference=maximum(abs.(alternate.-tight)),minimum_eigenvalue=NaN))
                end
                if rule=="practical" && N==21
                    public=solve(prob,WeakLocal(k,Rodas5(autodiff=false));reltol=PRIMARY_RTOL,abstol=PRIMARY_ATOL,
                        saveat=dense,save_everystep=false,maxiters=10^7)
                    push!(CHECKS,(problem=name,T=T,rule=rule,target_positive=N,
                        comparison="public WeakLocal versus independent weighted factors",maximum_difference=maximum(abs.(public.u.-tight)),minimum_eigenvalue=NaN))
                end
            end
            write_csv(joinpath(OUT,"horizon-diagnostic.csv"),ROWS)
            write_csv(joinpath(OUT,"reference-checks.csv"),REFS)
            !isempty(CHECKS) && write_csv(joinpath(OUT,"solver-checks.csv"),CHECKS)
        end
    end
end
source_digest()==SOURCE_HASH || error("Package source changed during diagnostic")
plot_horizon_errors(ROWS)
open(joinpath(OUT,"run-metadata.txt"),"w") do io
    println(io,"Generated UTC: ",now(UTC))
    println(io,"Julia: ",VERSION)
    println(io,"OS: ",Sys.KERNEL," / ",Sys.ARCH)
    println(io,"CPU: ",Sys.cpu_info()[1].model)
    println(io,"Julia threads: ",Threads.nthreads())
    println(io,"Source SHA256: ",SOURCE_HASH)
    println(io,"Source hash verified unchanged after all numerical solves.")
    println(io,"Driver SHA256: ",bytes2hex(sha256(read(@__FILE__))))
    println(io,"Source project: ",pathof(CaputoDiffEq))
    println(io,"Linear: alpha=0.6, u0=0, f(u,p,t)=p-u, p=1.")
    println(io,"Riccati: alpha=0.75, u0=0, xi=1, rho=-0.64, nu=0.39, kappa=1.15; parameters passed through p.")
    println(io,"Horizons: 0.1, 1, 20. Arithmetic: Float64 / ComplexF64.")
    println(io,"Primary finite-factor reference solves y_j'=-lambda_j*y_j+c_j*f(u0+sum(y),p,t), y(0)=0, independently of the package weak-local implementation, with exact analytic Jacobians.")
    println(io,"Rodas5 reltol=",PRIMARY_RTOL,", abstol=",PRIMARY_ATOL,
        "; tighter checks reltol=",TIGHT_RTOL,", abstol=",TIGHT_ATOL,
        "; alternate Rodas4P reltol=",ALTERNATE_RTOL,", abstol=",ALTERNATE_ATOL,".")
    println(io,"Tolerance checks cover all practical configurations and legacy target21; alternate checks cover targets21/127/255. Public WeakLocal comparisons are supplementary checks for practical target21.")
    println(io,"Float64 symmetric spectral solutions are conditioning diagnostics only, never used as a reference; positivity of computed eigenvalues does not imply accurate physical dynamics.")
    println(io,"All primary errors are unnormalised absolute maxima at the same ",TIME_STEPS+1,
        " uniform nodes per horizon (complex modulus for Riccati). IMEX uses ",TIME_STEPS," uniform steps.")
    println(io,"Supplementary dense errors and solver checks use the union of the uniform grid and 2049 cubic-graded nodes; they are not plotted.")
    println(io,"Kernel L1 is the integral of the absolute kernel difference; kernel_l1_relative divides it by T^alpha/Gamma(alpha+1). Quadrature uses the substitution t=T*x^(1/alpha).")
    println(io,"Total, finite-factor, and IMEX-time errors are direct solution differences. They do not add as scalars and need not change monotonically because of cancellation.")
    println(io,"Linear fractional reference: 1-E_alpha(-t^alpha), evaluated with MittagLeffler.")
    println(io,"Riccati references are regenerated for every horizon with ",FINE_REFERENCE_STEPS,
        " graded predictor-corrector steps and ",COARSE_REFERENCE_STEPS,"-step refinement checks; grading exponent (1+alpha)/alpha.")
    println(io,"Reference interpolation subtracts and restores f(u0,p,0)*t^alpha/Gamma(alpha+1). Reference CSV hashes and measured discrepancies are in reference-checks.csv.")
    println(io,"Reference, quadrature, and ODE solver checks are empirical, not certified bounds.")
    println(io,"Legacy target21 means m=3,n=7 with original horizon-independent endpoints and unoptimised zero mode.")
    println(io,"Practical targets21/127/255 (all horizons) and63 (T=20) mean the requested positive-node budget, rule=:practical, T=problem.T, optimize_zero=true. Actual m,n and total factor counts are recorded.")
    println(io,"The practical interval bounds use the nominal target_N, not the rounded m*n: lower=(0.65/T)*exp(3.1*H-1.8*sqrt(target_N)/((1.5-H)*A)), upper=exp(3*H^(-0.4)+1.8*sqrt(target_N)/(H*A))/T, H=alpha-0.5, A=sqrt(1/H+1/(1.5-H)).")
    println(io,"Main plot compares practical targets21/255: actual22/257 factors for linear and21/253 for Riccati. Legacy and additional counts remain in raw CSV data.")
    println(io,"time-refinement.csv compares target255 with1024/4096 IMEX steps on the same1025 uniform nodes; each finer solve's own-node total error is also saved. These checks do not certify a global tolerance or a fully converged factor approximation.")
    println(io,"Diagnostic durations include compilation and are not benchmark timings.")
    println(io,"Figure weak_markovian_horizons.pdf is rendered with Plots from numerical Julia computations; no generative images are used.")
    for filename in ("Project.toml","Manifest.toml")
        path=joinpath(dirname(dirname(pathof(CaputoDiffEq))),filename)
        if isfile(path)
            println(io,filename," SHA256: ",bytes2hex(sha256(read(path))))
            cp(path,joinpath(OUT,filename);force=true)
        end
    end
end
println("Wrote reproducible diagnostics to ",OUT);flush(stdout)
