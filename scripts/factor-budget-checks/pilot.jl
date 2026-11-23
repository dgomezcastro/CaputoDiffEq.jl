using CaputoDiffEq, OrdinaryDiffEq, SpecialFunctions, MittagLeffler
using LinearAlgebra, QuadGK, SHA, Dates, Printf
import SciMLBase
BLAS.set_num_threads(1)

const RESULTS=get(ENV, "CAPUTO_RESULTS_DIR", joinpath(pwd(), "paper-results"))
const OUT=joinpath(RESULTS,"factor-budget-checks")
mkpath(OUT)
const ARCHIVE=joinpath(RESULTS,"prior-pc-n1024-benchmarks","weak-markovian-horizons")
const EXPECTED_SOURCE="3fe3ea2206f925356c850905e3b3e8baffc75c81218ad23a1fc2e46265b57654"
const PARAMS=(rho=-0.64,nu=0.39,kappa=1.15,xi=1.0)
const REFERENCE_HASHES=Dict(0.1=>"8ba52e0ed5ce04d17379a208834f6627781a1e217179b2045163a8d229001cdf",1.0=>"9c0e18eaf1e4be1ca8f23c12f527c0f251702b4659bf1c1dda1a27d85bae4989",20.0=>"0fd4ecd2aacb7473848cfa3bdb6a288cdc30ca18c9e700572cd399716d49f879")
const REFERENCE_ERRORS=Dict(0.1=>4.665906644943449e-10,1.0=>2.0323372559688798e-8,20.0=>2.2005732050534663e-7)
linear_f(u,p,t)=p-u
linear_du(u,p,t)=-one(u)
riccati_f(u,p,t)=-(p.xi^2+im*p.xi)/2+(im*p.rho*p.nu*p.xi-p.kappa)*u+p.nu^2*u^2/2
riccati_du(u,p,t)=(im*p.rho*p.nu*p.xi-p.kappa)+p.nu^2*u
linear_reference(t)=t==0 ? 0.0 : 1-mittleff(0.6,-t^0.6)
function source_digest()
    src=dirname(pathof(CaputoDiffEq))
    files=sort([joinpath(root,f) for (root,_,names) in walkdir(src) for f in names if endswith(f,".jl")])
    buffer=IOBuffer()
    for path in files
        write(buffer,relpath(path,dirname(src)),UInt8(0),read(path),UInt8(0))
    end
    bytes2hex(sha256(take!(buffer)))
end
source_digest()==EXPECTED_SOURCE || error("unexpected source")
metadata=read(joinpath(ARCHIVE,"run-metadata.txt"),String)
occursin(EXPECTED_SOURCE,metadata) || error("reference source mismatch")
occursin("xi=1, rho=-0.64, nu=0.39, kappa=1.15",metadata) || error("reference parameters mismatch")

function finance_reference(T)
    path=joinpath(ARCHIVE,"reference-finance-T$(T).csv")
    bytes2hex(sha256(read(path)))==REFERENCE_HASHES[T] || error("reference hash mismatch")
    rows=[parse.(Float64,split(line,',')) for line in readlines(path)[2:end]]
    ts=first.(rows)
    us=[row[2]+im*row[3] for row in rows]
    length(ts)==16385 && first(ts)==0 && last(ts)==T && all(>(0),diff(ts)) || error("invalid reference")
    lead=riccati_f(0im,PARAMS,0.0)/gamma(1.75)
    rem=us.-lead.*ts.^0.75
    return t->begin
        t<=ts[1] && return us[1]
        t>=ts[end] && return us[end]
        j=searchsortedlast(ts,t)
        theta=(t-ts[j])/(ts[j+1]-ts[j])
        (1-theta)*rem[j]+theta*rem[j+1]+lead*t^0.75
    end
end
function weighted_reference(prob,k,df,ts;reltol=1e-11,abstol=1e-13,algorithm=Rodas5(autodiff=false))
    c,r=weights(k)
    f=(y,p,t)->-r.*y .+ c.*prob.f(prob.u0+sum(y),p,t)
    jac=(y,p,t)->c*transpose(fill(df(prob.u0+sum(y),p,t),length(c)))-Diagonal(r)
    ode=ODEProblem(ODEFunction(f;jac),zeros(typeof(prob.u0),length(c)),(0.0,prob.T),prob.p)
    sol=OrdinaryDiffEq.solve(ode,algorithm;reltol,abstol,saveat=ts,save_everystep=false,maxiters=10^7)
    SciMLBase.successful_retcode(sol) || error("weighted factor solve failed: $(sol.retcode)")
    sol.t==ts || error("save grid mismatch")
    return [prob.u0+sum(y) for y in sol.u],sol.destats.naccept,sol.destats.nreject
end
function kernel_l1(k,T)
    mass=T^k.α/gamma(k.α+1)
    quadgk(0.0,1.0;rtol=3e-10,atol=2e-13) do x
        t=T*x^(1/k.α)
        abs(mass-kernel(k,t)*T/k.α*x^(1/k.α-1))
    end
end
function write_csv(name,rows)
    isempty(rows) && return
    open(joinpath(OUT,name),"w") do io
        println(io,join(keys(first(rows)),','))
        for row in rows
            println(io,join(values(row),','))
        end
    end
end
const ROWS=NamedTuple[]
const CHECKS=NamedTuple[]
for T in (0.1,1.0,20.0)
    uniform=collect(range(0,T,length=4097))
    dense=sort!(unique!(vcat(uniform,T.*(collect(0:2048)./2048).^3)))
    fr=finance_reference(T)
    for (name,prob,df,reference) in
        (("linear",CaputoODEProblem(linear_f,0.0,0.6,T,1.0),linear_du,linear_reference),
         ("riccati",CaputoODEProblem(riccati_f,0im,0.75,T,PARAMS),riccati_du,fr))
        refdense=reference.(dense)
        previous=nothing
        for target in (127,255)
            k=WeakLocalApproximationBB2023(prob.α,target;T)
            c,rates=weights(k)
            println("START ",(name,T,target,length(c))," maxrate=",maximum(rates));flush(stdout)
            l1,qerr=kernel_l1(k,T)
            factor,accepted,rejected=weighted_reference(prob,k,df,dense)
            if previous!==nothing
                push!(CHECKS,(problem=name,T=T,target=target,check="target127_vs255",maximum_difference=maximum(abs.(previous.-factor))))
            end
            previous=factor
            if target==255 && T==20.0
                tight,_,_=weighted_reference(prob,k,df,dense;reltol=1e-13,abstol=1e-15)
                push!(CHECKS,(problem=name,T=T,target=target,check="weighted_tolerance_refinement",maximum_difference=maximum(abs.(factor.-tight))))
                alternate,_,_=weighted_reference(prob,k,df,dense;reltol=1e-12,abstol=1e-14,algorithm=Rodas4P(autodiff=false))
                push!(CHECKS,(problem=name,T=T,target=target,check="Rodas4P_vs_tightRodas5",maximum_difference=maximum(abs.(alternate.-tight))))
            end
            for steps in (1024,4096)
                ts=collect(range(0,T,length=steps+1))
                indices=searchsortedfirst.(Ref(dense),ts)
                dense[indices]==ts || error("comparison grid mismatch")
                imex=solve(prob,WeakLocal(k,CaputoDiffEq.IMEXEuler(T/steps)))
                maximum(abs.(imex.t.-ts))<=8eps(T) || error("IMEX grid mismatch")
                ek=maximum(abs.(factor[indices].-refdense[indices]))
                eh=maximum(abs.(imex.u.-factor[indices]))
                e=maximum(abs.(imex.u.-refdense[indices]))
                push!(ROWS,(problem=name,alpha=prob.α,T=T,target=target,m=k.m,n=k.n,factors=length(c),
                    time_steps=steps,kernel_l1=l1,relative_kernel_l1=l1/(T^prob.α/gamma(prob.α+1)),
                    quadrature_estimate=qerr,maxrate=maximum(rates),
                    finite_factor_error=ek,finite_factor_dense_error=maximum(abs.(factor.-refdense)),
                    imex_time_error=eh,imex_total_error=e,terminal_error=abs(imex.u[end]-refdense[end]),
                    accepted_factor_steps=accepted,rejected_factor_steps=rejected,
                    fractional_reference_refinement=name=="riccati" ? REFERENCE_ERRORS[T] : 0.0))
                @printf("%s T=%g target=%d factors=%d steps=%d L1rel=%.6g eK=%.6g eh=%.6g e=%.6g\n",name,T,target,length(c),steps,l1/(T^prob.α/gamma(prob.α+1)),ek,eh,e)
                flush(stdout)
            end
            write_csv("pilot-results.csv",ROWS)
            write_csv("pilot-checks.csv",CHECKS)
        end
    end
end
source_digest()==EXPECTED_SOURCE || error("source changed during pilot")
open(joinpath(OUT,"metadata.txt"),"w") do io
    println(io,"Generated UTC: ",now(UTC),"; Julia ",VERSION,"; Julia threads ",Threads.nthreads(),"; BLAS threads ",BLAS.get_num_threads())
    println(io,"Source SHA256: ",EXPECTED_SOURCE)
    println(io,"Pilot SHA256: ",bytes2hex(sha256(read(@__FILE__))))
    println(io,"CPU: ",Sys.cpu_info()[1].model)
    println(io,"Archival source: ",ARCHIVE)
    println(io,"Reference metadata parameters and each CSV SHA256 verified before use.")
    for T in (0.1,1.0,20.0)
        println(io,"Reference T=",T," SHA256: ",REFERENCE_HASHES[T],"; 8192/16384 PC refinement difference ",REFERENCE_ERRORS[T])
    end
    println(io,"Practical targets127/255 use horizon-matched BB2023 parameters and optimized zero mode; actual m*n+1 counts recorded.")
    println(io,"Independent weighted states y_i'=-lambda_i*y_i+w_i*f(u0+sum(y),p,t); exact analytic Jacobian; primary Rodas5 rtol1e-11 atol1e-13.")
    println(io,"Target255 T20 checks: tightened Rodas5 rtol1e-13 atol1e-15 and Rodas4P rtol1e-12 atol1e-14.")
    println(io,"Error maxima on each uniform IMEX grid; dense reference comparisons on union of 4097 uniform and2049 cubic graded nodes.")
    println(io,"IMEX refined independently from1024 to4096 steps. All error checks empirical, not certified bounds. No benchmark timing claims.")
end
println("DONE: ",OUT)
