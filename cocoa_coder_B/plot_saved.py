import csv
import os
from pathlib import Path

from run import OUTPUT, figures


def read_scores(path, numeric):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in numeric:
            row[key] = float(row[key]) if row[key] else None
    return rows


def main():
    source = Path(os.environ.get("COCOA_PLOT_SOURCE", str(OUTPUT / "xquad_lexical_full")))
    results = [row for row in read_scores(source / "results.csv", ("cost", "accuracy", "budget"))
               if row["status"] == "ok"]
    pairs = read_scores(source / "pair_dependence.csv", ("covariance", "topic_adjusted_covariance"))
    figures(source, results, pairs)


if __name__ == "__main__":
    main()
