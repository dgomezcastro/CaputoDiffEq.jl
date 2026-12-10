# Exact post-solve error bound for the two scalar examples with alpha = 3/5 and T=1.
# All inputs to the convolution are the exact dyadic values stored by the solver.
const PCExact = Rational{BigInt}
const PCScale = big(2)^96

# Gamma is increasing above 2 (log convexity and Gamma(1)=Gamma(2)).
# Shift to x+2 so the directed bounds also cover x=8/5.
function invgamma_enclosure(x::PCExact)
    @assert x >= 1
    shifted = x + 2
    lo = setrounding(BigFloat, RoundDown) do
        gamma(BigFloat(shifted, RoundDown))
    end
    hi = setrounding(BigFloat, RoundUp) do
        gamma(BigFloat(shifted, RoundUp))
    end
    return x * (x + 1) / PCExact(hi), x * (x + 1) / PCExact(lo)
end

function pc_gain_upper(Lu, mass_upper)
    Lu == 0 && return mass_upper
    @assert Lu == 1
    # For a_k = 1/Gamma(1+3k/5), a_{k+5} <= a_k/6 by recurrence.
    # Bound each of the five tails starting at k=30,...,34.
    term(k) = last(invgamma_enclosure(1 + big(3)*k//5))
    return mass_upper * (sum(term, 0:29) + 6//5 * sum(term, 30:34))
end

# Downward dyadic approximation to x^(3/5)/Gamma(8/5).
# The MPFR fifth-root guess is verified against integers before use.
function pc_mass_lower(x, invgamma_lower)
    @assert 0 <= x <= 1
    n = floor(BigInt, (BigFloat(x)^(BigFloat(3)/5))*PCScale)
    fifth_power = div(numerator(x)^3 * PCScale^5, denominator(x)^3)
    while n^5 > fifth_power
        n -= 1
    end
    while (n+1)^5 <= fifth_power
        n += 1
    end
    return floor(BigInt, n * invgamma_lower) // PCScale
end

function audit_pc_trajectory(sol, f, Lu, Lt)
    times, states, data = PCExact.(sol.t), PCExact.(sol.u), PCExact.(sol.g)
    @assert first(times) == 0 && last(times) == 1
    @assert first(states) == 0 && all(>(0), diff(times))
    inv_lo, inv_hi = invgamma_enclosure(big(8)//5)
    @assert inv_hi < 2 && inv_hi-inv_lo < 1//PCScale
    # Flooring the power and the mass costs at most 2/S and 1/S.
    # Uncertainty in the reciprocal gamma contributes at most 1/S.
    mass_error = 4//PCScale
    gain = pc_gain_upper(Lu, inv_hi)
    masses = Dict{PCExact,PCExact}()
    mass(t) = get!(() -> pc_mass_lower(t, inv_lo), masses, t)

    slopes = diff(data) ./ diff(times)
    # Exact ramp representation of the piecewise affine data. Replacing
    # each slope by its magnitude gives the auxiliary variation F.
    jumps = diff(vcat(zero(PCExact), slopes))
    variation_jumps = diff(vcat(zero(PCExact), abs.(slopes)))
    sum_abs = abs(data[1])
    previous_defect = maximum_defect = zero(PCExact)
    previous_F_lower = maximum_D = magnitude = zero(PCExact)
    data_error = maximum(abs(f(states[i], times[i]) - data[i]) for i in eachindex(times))
    for i in eachindex(slopes)
        t = times[i+1]
        v = data[1] * mass(t)
        F = abs(data[1]) * mass(t)
        sum_abs += abs(jumps[i])
        for j in 1:i
            x = t - times[j]
            # K_{alpha+2}(x)=x*K_{alpha+1}(x)/(1+alpha).
            ramp_mass = 5//8 * x * mass(x)
            v += jumps[j] * ramp_mass
            F += variation_jumps[j] * ramp_mass
        end
        # |variation_jumps[j]| <= |jumps[j]|. On [0,1] the same
        # absolute allowance covers K_{alpha+2} and K_{alpha+1}.
        radius = sum_abs * mass_error
        defect = abs(v - states[i+1]) + radius
        h = times[i+1] - times[i]
        magnitude = max(magnitude, abs(data[i]), abs(data[i+1]))
        holder = 2magnitude * (mass(h/2) + mass_error)
        variation_upper = F + radius - previous_F_lower
        @assert variation_upper >= 0
        H = Lu * min(variation_upper, holder) + Lt*h/2
        maximum_D = max(maximum_D, H + Lu*max(defect, previous_defect) + data_error)
        maximum_defect = max(maximum_defect, defect)
        previous_defect = defect
        previous_F_lower = F - radius
    end
    return maximum_defect + gain * maximum_D
end
