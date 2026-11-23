"""Build manuscript table CSVs from the raw Julia experiment outputs."""
import argparse
import csv
import math
from fractions import Fraction
from pathlib import Path

PROBLEMS = {"linear": "Linear", "riccati": "Riccati", "asian": "Asian"}


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, fields, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields.split())
        writer.writerows(rows)


def build_tables(root):
    tables = root / "tables"
    tables.mkdir(exist_ok=True)
    asian = root / "geometric-asian"
    figures = root / "figure-runs"

    certified = sorted(read(root / "certified-pc.csv"),
                       key=lambda r: (r["problem"], -float(r["tolerance"])))
    forcing = {"linear": "Relaxation", "quadratic_forcing": "Quadratic"}
    write(tables / "certified-pc.csv", "forcing tol accepted rejected bound nodal", (
        (forcing[r["problem"]], r["tolerance"], r["accepted"], r["rejected"],
         r["audited_bound"], r["nodal_error"]) for r in certified))

    common = read(root / "common-grid.csv") + read(asian / "common-grid.csv")
    benchmarks = read(figures / "benchmark-T20.csv")
    errors = {(r["problem"], r["method"], int(r["steps"])): float(r["nodal_error"])
              for r in benchmarks if r["method"].endswith(" graded")}
    errors.update({("asian", r["method"], int(r["steps"])): float(r["own_error"])
                   for r in common if r["problem"] == "asian" and r["method"].endswith(" graded")})
    orders = []
    for key, problem in PROBLEMS.items():
        for scheme, n in (("AB1", 256), ("PC", 1024)):
            e1, e2, e4 = (errors[key, scheme + " graded", k*n] for k in (1, 2, 4))
            orders.append((problem, scheme, n, e1, e2, e4, math.log2(e1/e2), math.log2(e2/e4)))
    write(tables / "graded-orders.csv", "problem scheme n e1 e2 e4 p1 p2", orders)

    grades = {(r["problem"], float(r["alpha"]), r["scheme"], float(r["r"]), int(r["N"])):
              (r["first"], r["nodal"], r["terminal"]) for r in read(root / "graded-validation/grading.csv")}
    grades.update({("asian", 0.75, "PC", float(r["r"]), int(r["n"])):
                   (r["first_node"], r["nodal"], r["terminal"]) for r in read(asian / "grading.csv")})
    grading = []
    for (key, alpha, scheme, power, n), (first, nodal, terminal) in grades.items():
        if n == 2048:
            coarse = grades[key, alpha, scheme, power, n//2][1]
            grading.append((PROBLEMS[key], alpha, scheme, str(Fraction(power).limit_denominator(100)),
                            first, nodal, terminal, math.log2(float(coarse)/float(nodal))))
    write(tables / "grading.csv", "problem alpha scheme power first nodal terminal order", grading)

    meshes = {"PC uniform": "Uniform", "PC graded": "Graded", "PC adaptive": "Capped",
              "PC uncapped": "Uncapped"}
    trajectories = []
    for r in common:
        method = r["method"]
        if method not in meshes:
            continue
        value = float(r["setting"])
        prescribed = method in ("PC uniform", "PC graded") and value == 1024
        adaptive = r["problem"] != "linear" and (method == "PC uncapped" or
                                                 method == "PC adaptive" and value == 2**-8)
        if prescribed or adaptive:
            trajectories.append((PROBLEMS[r["problem"]], meshes[method], r["steps"], r["own_error"],
                                 r["common_error"], r["max_time"], r["terminal_error"]))
    write(tables / "common-grid.csv", "problem mesh steps nodal common peak terminal", trajectories)

    forced = read(root / "forced-relaxation.csv")
    meshes_at_scale = {}
    for row in forced:
        k = int(-math.log2(float(row["epsilon"])))
        mesh = (row["mesh"], float(row["r"]) if row["r"] else None)
        meshes_at_scale.setdefault(k, {})[mesh] = row
    comparison_meshes = [("adaptive", None), ("uniform", 1.0), ("graded", 1.5),
                         ("graded", 3.0), ("right-graded", 3.0)]
    forced_table = []
    for k, measurements in sorted(meshes_at_scale.items()):
        rows = [measurements[mesh] for mesh in comparison_meshes]
        steps, = {row["steps"] for row in rows}
        forced_table.append((k, steps, *(row["trajectory"] for row in rows)))
    write(tables / "forced-relaxation.csv", "k steps adaptive uniform leftweak leftstrong rightstrong",
          forced_table)

    kernels = {(r["problem"], float(r["T"]), r["rule"]):
               (100*float(r["kernel_l1_relative"]), r["imex_total_error"])
               for r in read(figures / "horizon-diagnostic.csv") if r["target_positive"] == "21"}
    kernels.update({("asian", float(r["T"]), "legacy" if r["rule"] == "fixed" else "practical"):
                    (100*float(r["relative_l1"]), r["nodal"]) for r in read(asian / "kernels.csv")})
    comparison = []
    for key, problem in PROBLEMS.items():
        for maturity in sorted({t for name, t, rule in kernels if name == key}):
            fixed, ef = kernels[key, maturity, "legacy"]
            practical, ep = kernels[key, maturity, "practical"]
            comparison.append((problem, maturity, fixed, practical, ef, ep))
    write(tables / "fixed-kernels.csv", "problem T fixed practical ef ep", comparison)

    matched = {}
    for r in read(root / "factor-time-validation.csv") + read(asian / "factor-time.csv"):
        if r["method"] == "ETD2" and float(r["time_error"]) <= 1e-7:
            key = r["problem"], int(r["factors"])
            if key not in matched or int(r["steps"]) < int(matched[key]["steps"]):
                matched[key] = r
    write(tables / "factor-time.csv", "problem factors steps eh ek total", (
        (PROBLEMS[r["problem"]], r["factors"], r["steps"], r["time_error"], r["kernel_error"],
         r["total_error"]) for r in matched.values()))

    prices = [r for r in read(asian / "prices.csv")
              if (int(r["steps"]), int(r["order"]), int(r["cutoff"])) == (4096, 20, 256)
              and float(r["K"]) in (90, 100, 110)]
    write(tables / "asian-prices.csv", "T K call put",
          ((r["T"], r["K"], r["call"], r["put"]) for r in prices))
    write(tables / "asian-pade.csv", "T re im change pc", (
        (r["T"], r["terminal_real"], r["terminal_imag"], r["pade_change"], r["pc_error"])
        for r in read(asian / "reference-checks.csv")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Overleaf figures/reproducibility directory")
    build_tables(parser.parse_args().results)
