#!/usr/bin/env python3
"""Rebuild the ablation report (CSV, Markdown table, debris-F1 figure)."""

import argparse

from marida.report import build_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", default="outputs/ablation")
    parser.add_argument("--out", default=None, help="Defaults to <workdir>/report")
    args = parser.parse_args()
    print(build_report(args.workdir, args.out)["markdown"])


if __name__ == "__main__":
    main()
