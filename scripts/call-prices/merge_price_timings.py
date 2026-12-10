"""Append the arithmetic mean of three complete pricing times to each price row."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile


def setting_key(row):
    return row["problem"], float(row["T"]), row["method"], float(row["setting"])


def merge_times(directory):
    samples = defaultdict(list)
    with (directory / "price-timings.csv").open(newline="") as stream:
        for record in csv.DictReader(stream):
            samples[setting_key(record)].append(record)

    price_path = directory / "price-convergence.csv"
    with price_path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        columns = list(reader.fieldnames)
        prices = list(reader)
    if "mean_pricing_seconds" not in columns:
        columns.append("mean_pricing_seconds")

    for row in prices:
        key = setting_key(row)
        records = samples.pop(key, [])
        if row["status"] == "ok":
            if sorted(int(r["repeat"]) for r in records) != [1, 2, 3]:
                raise ValueError(f"{key} requires exactly three timing samples")
            if any(r["status"] != "ok" or r["transforms"] != row["transforms"]
                   or int(r["total_steps"]) != int(row["total_steps"]) for r in records):
                raise ValueError(f"Timing and price runs differ at {key}")
            nanoseconds = sum(int(r["pricing_ns"]) for r in records)
            row["mean_pricing_seconds"] = nanoseconds / 3_000_000_000
        else:
            if [(r["repeat"], r["status"]) for r in records] != [("0", "failed warmup")]:
                raise ValueError(f"Timing and price failure records differ at {key}")
            row["mean_pricing_seconds"] = "NaN"
    if samples:
        raise ValueError(f"Timing samples have no matching price row: {list(samples)}")

    with NamedTemporaryFile("w", dir=directory, newline="", delete=False) as stream:
        destination = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(prices)
    destination.chmod(price_path.stat().st_mode)
    destination.replace(price_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="call-prices directory containing both payoffs")
    root = parser.parse_args().root
    for payoff in ("european", "geometric-asian"):
        for horizon in ("T0.1", "T1", "T20"):
            merge_times(root / payoff / horizon)
