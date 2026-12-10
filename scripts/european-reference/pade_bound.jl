#   CAPUTO_RESULTS_DIR=RESULTS julia --project=. scripts/european-reference/pade_bound.jl
# Bound the error of the computed [40/40] approximant on 0 <= t <= 20, for the
# exact decimal Riccati parameters in the manuscript, and of the saved
# reference trajectories in RESULTS.
include(joinpath(@__DIR__, "..", "shared", "european_riccati_pade.jl"))

const Exact = Rational{BigInt}
const ComplexExact = Complex{Exact}
const SCALE = big(2)^512
norm1(z) = abs(real(z)) + abs(imag(z))
dyadic(x) = round(BigInt, x * SCALE) // SCALE

function witness_polynomial(pade, degree)
    # Chebyshev interpolation constructs a candidate. Its accuracy is
    # verified below using its actual dyadic monomial coefficients.
    m = degree + 1
    angles = [(big(pi) * (2j+1)) / (2m) for j in 0:degree]
    values = [evaluate(pade, 5 * (1 + cos(theta))) for theta in angles]
    coeffs = [2sum(values .* cos.(k .* angles)) / m for k in 0:degree]
    coeffs[1] /= 2
    result = zeros(Complex{BigFloat}, m)
    previous = zeros(BigFloat, m)
    current = zeros(BigFloat, m)
    current[1] = 1
    for k in 0:degree
        result .+= coeffs[k+1] .* current
        following = -2current - previous
        following[2:end] .+= 4 .* current[1:end-1]
        if k == 0
            following ./= 2
        end
        previous, current = current, following
    end
    result[1] = 0
    return [complex(dyadic(real(v)), dyadic(imag(v))) for v in result]
end

function product(a, b)
    c = zeros(ComplexExact, length(a)+length(b)-1)
    for i in eachindex(a), j in eachindex(b)
        c[i+j-1] += a[i]*b[j]
    end
    return c
end

function caputo_residual(w)
    # w uses x=t^(3/4)/10. Enclose gamma ratios with directed MPFR
    # rounding before doing the remaining arithmetic over the rationals.
    a = complex(-1//2, -1//2)
    b = complex(-115//100, (-64//100)*(39//100))
    c = (39//100)^2 / 2
    r = -c .* product(w,w)
    r[1:length(w)] .-= b .* w
    r[1] -= a
    uncertainty = zero(Exact)
    for k in 1:length(w)-1
        num, den = BigFloat(1+3k//4), BigFloat(1+3(k-1)//4)
        lo = Exact(setrounding(() -> gamma(num), BigFloat, RoundDown)) /
             (10 * Exact(setrounding(() -> gamma(den), BigFloat, RoundUp)))
        hi = Exact(setrounding(() -> gamma(num), BigFloat, RoundUp)) /
             (10 * Exact(setrounding(() -> gamma(den), BigFloat, RoundDown)))
        lower = floor(BigInt, lo*SCALE)//SCALE
        upper = ceil(BigInt, hi*SCALE)//SCALE
        r[k] += w[k+1]*lower
        uncertainty += norm1(w[k+1])*(upper-lower)
    end
    return r, uncertainty
end

function bernstein_blocks(a, depth)
    n = length(a)-1
    bern = [sum(a[k+1] * (binomial(big(i),k)//binomial(big(n),k))
                for k in 0:i) for i in 0:n]
    blocks = [bern]
    for _ in 1:depth
        nextblocks = Vector{typeof(bern)}()
        for block in blocks
            tmp = copy(block)
            left, right = similar(tmp), similar(tmp)
            for k in 0:n
                left[k+1], right[n-k+1] = tmp[1], tmp[n-k+1]
                for j in 1:n-k
                    tmp[j] = (tmp[j]+tmp[j+1])/2
                end
            end
            push!(nextblocks, left, right)
        end
        blocks = nextblocks
    end
    return blocks
end

hull_bound(coeffs) = maximum(norm1, coeffs)
function denominator_lower(coeffs)
    return max(minimum(real,coeffs), -maximum(real,coeffs),
               minimum(imag,coeffs), -maximum(imag,coeffs), 0)
end

# Evaluate w on a dyadic grid in x. The fourth-power comparison encloses
# x=t^(3/4)/10 exactly, even at startup. Integer Horner rounds down each
# component by less than 1/SCALE per operation on 0 <= x <= 1.
function bound_saved_values(w, derivative_bound, residual_bound, times, values, target)
    bits = 80
    unit = big(2)^bits
    wr = [BigInt(real(c)*SCALE) for c in w]
    wi = [BigInt(imag(c)*SCALE) for c in w]
    margin = derivative_bound/unit + 2length(w)//SCALE + residual_bound
    @assert target > margin
    radius_squared = (target-margin)^2
    for (t, stored) in zip(times, values)
        j = floor(BigInt, BigFloat(t)^BigFloat(0.75)*unit/10)
        tcube = Exact(t)^3
        # At an exact grid boundary the MPFR starting guess can differ by one.
        (10j//unit)^4 > tcube && (j -= 1)
        (10(j+1)//unit)^4 <= tcube && (j += 1)
        @assert 0 <= j < unit && (10j//unit)^4 <= tcube < (10(j+1)//unit)^4
        re, imv = wr[end], wi[end]
        for k in length(w)-1:-1:1
            re = wr[k] + ((j*re) >> bits)
            imv = wi[k] + ((j*imv) >> bits)
        end
        @assert (re//SCALE-Exact(real(stored)))^2 +
                (imv//SCALE-Exact(imag(stored)))^2 < radius_squared
    end
    @printf("verified %d saved values below %.5g\n", length(times), Float64(target))
end

function bound_pade_error()
    r40 = diagonal_pade(riccati_coefficients(96), 40)
    w = witness_polynomial(r40, 96)
    # Interpret the high-precision Padé coefficients as exact dyadics.
    to_x(a) = [ComplexExact(v)*big(10)^(k-1) for (k,v) in enumerate(a)]
    q, p = to_x(r40.q), to_x(r40.p)
    diff = product(w,q)
    diff[1:length(p)] .-= p
    residual, radius = caputo_residual(w)
    wmax = maximum(hull_bound, bernstein_blocks(w, 3))
    defect = maximum(hull_bound, bernstein_blocks(residual, 3)) + radius
    ratios = map(bernstein_blocks(diff, 5), bernstein_blocks(q, 5)) do numerator, denominator
        lower = denominator_lower(denominator)
        @assert lower > 0
        hull_bound(numerator) / lower
    end
    # The exact solution and w lie in the unit disk. Dissipativity
    # bounds their separation by the residual divided by kappa-nu^2.
    @assert wmax < 1
    mu = 115//100 - (39//100)^2
    total = defect/mu + maximum(ratios)
    @printf("w bound %.8g; Caputo residual %.6e; Pade/w %.6e; exact/Pade %.6e\n",
            Float64(wmax), Float64(defect), Float64(maximum(ratios)), Float64(total))
    @assert wmax < 783//1000 && defect < 446//big(10)^20
    @assert maximum(ratios) < 11//big(10)^35 && total < 45//big(10)^19
    derivative = [k*w[k+1] for k in 1:length(w)-1]
    slope = maximum(hull_bound, bernstein_blocks(derivative, 3))
    for (folder, bound) in (("short-horizon-benchmarks/T0.1", 144//big(10)^13),
                            ("short-horizon-benchmarks/T1", 764//big(10)^12),
                            ("", 829//big(10)^11))
        times, values = reference_nodes(joinpath(get(ENV, "CAPUTO_RESULTS_DIR", joinpath(pwd(), "paper-results")), folder, "reference-finance.csv"))
        @assert length(times) == length(values) == 65537
        bound_saved_values(w, slope, defect/mu, times, values, bound)
        if isempty(folder)
            grid = collect(range(0.0, 20.0, length=1025))
            leading = (-0.5-0.5im)/gamma(1.75)
            remainder = values .- leading .* times.^0.75
            interp = map(grid) do t
                t == first(times) && return first(values)
                t == last(times) && return last(values)
                j = min(searchsortedlast(times,t), length(times)-1)
                theta = (t-times[j])/(times[j+1]-times[j])
                (1-theta)*remainder[j] + theta*remainder[j+1] + leading*t^0.75
            end
            bound_saved_values(w, slope, defect/mu, grid, interp, 827//big(10)^11)
        end
    end
end

setprecision(bound_pade_error, BigFloat, 1024)
