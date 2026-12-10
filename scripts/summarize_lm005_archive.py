"""Recover whole-step alignment from the immutable LM-004 RMS archive."""

import argparse
import csv
from pathlib import Path
from statistics import mean


def summarize(root):
    def read(name):
        with (root / name).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def key(row):
        return row["arm"], row["seed"], row["id"]

    density = {key(row): row["density_group"] for row in read("per_image.csv")}
    rows = {(key(row), int(row["round"])): row for row in read("round_rms.csv")}
    groups = {}
    for (case, step), row in rows.items():
        if step == 1:            # The archive has no initial h0 RMS.
            continue
        current, update = float(row["state_rms"]), float(row["update_rms"])
        previous = float(rows[case, step - 1]["state_rms"])
        if previous == 0 or update == 0:
            raise ValueError("Cannot reconstruct a cosine from zero RMS")
        cosine = (current**2 - previous**2 - update**2) / (2 * previous * update)
        if abs(cosine) > 1.00001:
            raise ValueError("Archive violates the same-support norm identity")
        for group in ("all", density[case]):
            groups.setdefault((case[0], case[1], step, group), []).append((current / previous, update / previous, cosine))
    for (arm, seed, step, group), values in sorted(groups.items()):
        growth, ratio, cosine = map(mean, zip(*values))
        yield {"arm": arm, "seed": seed, "round": step, "density_group": group, "images": len(values),
               "current_to_previous_rms": growth, "update_to_previous_rms": ratio,
               "reconstructed_whole_step_cosine": cosine}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("reports/LM-004"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = list(summarize(args.archive))
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
