#!/usr/bin/env python3
"""Rebuild the ablation report (CSV, Markdown table, debris-F1 figure)."""

import argparse

from marida.report import build_report, seed_summary, seed_table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", default="outputs/ablation")
    parser.add_argument("--out", default=None, help="Defaults to <workdir>/report")
    parser.add_argument("--seeds", nargs="+", metavar="DIR",
                        help="Pool repeated ablations (one directory per seed) into mean ± sd")
    args = parser.parse_args()
    if args.seeds:
        print(seed_table(seed_summary(args.seeds)))
        return
    print(build_report(args.workdir, args.out)["markdown"])


if __name__ == "__main__":
    main()
