"""Reproduce the uniform-PC call price refinements using NumPy and SciPy."""

import argparse
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.fft import fft, ifft, next_fast_len
from scipy.special import gamma, roots_legendre


def contour_quadrature(order, cutoff):
    """Gauss–Legendre nodes and weights on [0,1], [1,2], ..., [cutoff/2,cutoff]."""
    nodes, weights = roots_legendre(order)
    edges = [0] + [2**i for i in range(cutoff.bit_length())]
    frequencies = []
    panel_weights = []
    for left, right in zip(edges, edges[1:]):
        frequencies.append((left + right) / 2 + (right - left) * nodes / 2)
        panel_weights.append(weights * (right - left) / 2)
    return np.concatenate(frequencies), np.concatenate(panel_weights)


def pc_weights(maturity, steps):
    """Uniform-grid Adams weights for lags 1,...,N, including the initial node."""
    alpha = 0.75
    step = maturity / steps
    diagonal = step**alpha / gamma(alpha + 2)
    lag = np.arange(1, steps + 1, dtype=float)
    predictor = np.ones(steps)
    predictor[1:] = -lag[1:]**alpha * np.expm1(alpha * np.log1p(-1 / lag[1:]))
    predictor *= step**alpha / gamma(alpha + 1)

    p = alpha + 1
    j = lag[:15]
    interior = np.empty(steps)
    initial = np.empty(steps)
    interior[:15] = (j + 1)**p - 2 * j**p + (j - 1)**p
    initial[:15] = (j - 1)**p - (j - p) * j**alpha
    # Factor out j^(p-2) from the binomial expansions of the two differences.
    # For j >= 16 the terms through j^(-16) resolve each weight in Float64.
    j = lag[15:]
    coefficients = [p * (p - 1) / 2]
    for k in range(3, 17):
        coefficients.append(coefficients[-1] * (p - k + 1) / k)
    scale = j**(p - 2)
    interior[15:] = 2 * scale * np.polynomial.polynomial.polyval(1 / j**2, coefficients[::2])
    initial[15:] = scale * np.polynomial.polynomial.polyval(-1 / j, coefficients)
    return predictor, diagonal * interior, diagonal * initial, diagonal


def riccati_moments(maturity, steps, exponents, asian, weights):
    kappa, theta, nu, rho, initial_variance = 1.15, 0.348, 0.39, -0.64, 0.09
    step = maturity / steps
    predictor_weights, interior_weights, initial_weights, diagonal = weights

    def rhs(state, node):
        z = exponents * node / steps if asian else exponents
        return z * (z - 1) / 2 + (rho * nu * z - kappa) * state + (nu * state)**2 / 2

    forcing = np.zeros((steps + 1, len(exponents)), dtype=complex)
    forcing[0] = rhs(0, 0)
    predictor_history = predictor_weights[:, None] * forcing[0]
    corrector_history = initial_weights[:, None] * forcing[0]
    integral = np.zeros_like(exponents)
    previous = initial_variance * forcing[0]

    def advance(start, stop):
        # History row j supplies the previous-node contributions to node j+1.
        # Complete the left half first. Its known forcing can then be added
        # to every row in the right half by the two causal convolutions.
        nonlocal integral, previous
        size = stop - start
        if size <= 32:
            for j in range(start, stop):
                predictor = predictor_history[j]
                corrector = corrector_history[j]
                if j > start:
                    history = forcing[start + 1:j + 1]
                    lags = slice(j - start - 1, None, -1)
                    predictor = predictor + np.einsum("j,jf->f", predictor_weights[lags], history)
                    corrector = corrector + np.einsum("j,jf->f", interior_weights[lags], history)
                corrector = corrector + diagonal * rhs(predictor, j + 1)
                forcing[j + 1] = rhs(corrector, j + 1)
                current = initial_variance * forcing[j + 1] + kappa * theta * corrector
                integral += step * (current + previous) / 2
                previous = current
            return

        middle = start + size // 2
        advance(start, middle)
        fft_size = next_fast_len(size)
        spectrum = fft(forcing[start + 1:middle + 1], n=fft_size, axis=0)
        for kernel, history in ((predictor_weights, predictor_history),
                                (interior_weights, corrector_history)):
            kernel_spectrum = fft(kernel[:size - 1], n=fft_size)
            convolution = ifft(kernel_spectrum[:, None] * spectrum, axis=0)
            # Wrapped coefficients lie before this slice of the convolution.
            history[middle:stop] += convolution[middle - start - 1:stop - start - 1]
        del spectrum, convolution
        advance(middle, stop)

    advance(0, steps)
    drift_time = maturity / 2 if asian else maturity
    return np.exp(integral + 0.05 * drift_time * exponents)


def call_prices(maturity, steps, order, cutoff, asian):
    """Return the prices at the full cutoff and at half that cutoff."""
    spot, rate = 100.0, 0.05
    frequencies, weights = contour_quadrature(order, cutoff)
    exponents = np.r_[1, 0.5 + 1j * frequencies]
    moments = np.empty_like(exponents)
    kernels = pc_weights(maturity, steps)
    # Bound each dense history array to about 128 MiB at large N.
    width = max(1, (128 * 1024**2) // ((steps + 1) * exponents.itemsize))
    for start in range(0, len(exponents), width):
        batch = slice(start, start + width)
        moments[batch] = riccati_moments(maturity, steps, exponents[batch], asian, kernels)
    contributions = weights * moments[1:].real / (0.25 + frequencies**2)
    discount = spot * np.exp(-rate * maturity)
    price = discount * (moments[0].real - contributions.sum() / np.pi)
    half_price = discount * (moments[0].real - contributions[:-order].sum() / np.pi)
    if not np.isfinite(price) or not np.isfinite(half_price):
        raise ArithmeticError(f"Nonfinite price for T={maturity}, N={steps}, Asian={asian}")
    return price, half_price


def write_rows(path, fields, rows):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False, newline="") as stream:
        temporary = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    if path.exists():
        temporary.chmod(path.stat().st_mode & 0o777)
    temporary.replace(path)


def apply_references(root, rows, steps):
    updates = []
    for (problem, maturity, n), row in rows.items():
        if n != steps:
            continue
        directory = "geometric-asian" if problem == "asian" else problem
        path = root / directory / f"T{maturity:g}" / "price-convergence.csv"
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            prices = list(reader)
        if not prices:
            raise ValueError(f"No pricing rows in {path}")
        reference = float(row["call"])
        for price in prices:
            if price["problem"] != problem or float(price["T"]) != maturity:
                raise ValueError(f"Unexpected payoff or maturity in {path}")
            call = float(price["call"])
            if np.isfinite(call) != (price["status"] == "ok"):
                raise ValueError(f"Call price and status disagree in {path}")
            price["reference"] = str(reference)
            price["price_error"] = str(abs(call - reference)) if np.isfinite(call) else "NaN"
        updates.append((path, fields, prices))
    for path, fields, prices in updates:
        write_rows(path, fields, prices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Refinement CSV; existing levels are reused")
    parser.add_argument("--max-steps", type=int, default=262144,
                        help="Largest uniform grid to compute, a power of two (default: 262144)")
    parser.add_argument("--apply", action="store_true",
                        help="Apply the finest reference to the six sibling convergence CSVs")
    args = parser.parse_args()
    if args.max_steps < 8192 or args.max_steps.bit_count() != 1:
        parser.error("--max-steps must be a power of two at least 8192")
    output = args.output
    fields = ("problem", "T", "steps", "order", "cutoff", "call", "cutoff_halving_change")
    rows = {}
    order = 20
    cutoffs = {(problem, maturity): cutoff for problem in ("european", "asian")
               for maturity, cutoff in ((0.1, 512), (1.0, 128),
                                        (20.0, 32 if problem == "asian" else 16))}
    if output.exists():
        with output.open(newline="") as stream:
            for row in csv.DictReader(stream):
                problem, maturity, n = row["problem"], float(row["T"]), int(row["steps"])
                key = (problem, maturity, n)
                if (key in rows or int(row["cutoff"]) != cutoffs[problem, maturity]
                        or int(row["order"]) != order or not np.isfinite(float(row["call"]))
                        or not np.isfinite(float(row["cutoff_halving_change"]))
                        or n < 8192 or n.bit_count() != 1):
                    raise ValueError(f"Unexpected reference row: {row}")
                rows[key] = row
    largest = max(args.max_steps, max((key[2] for key in rows), default=0))
    levels = [2**power for power in range(13, largest.bit_length())]
    for (problem, maturity), cutoff in cutoffs.items():
        for n in levels:
            key = (problem, maturity, n)
            if key in rows:
                continue
            price, half = call_prices(maturity, n, order, cutoff, problem == "asian")
            rows[key] = dict(zip(fields, (problem, maturity, n, order, cutoff, price,
                                          abs(price - half))))
            keys = [(p, t, k) for p, t in cutoffs for k in levels if (p, t, k) in rows]
            write_rows(output, fields, (rows[key] for key in keys))
            print(f"{problem}, T={maturity:g}, N={n}: {price:.15g}", flush=True)
    if args.apply:
        apply_references(output.parent, rows, largest)


if __name__ == "__main__":
    main()
