"""Command-line interface.

    fraudbench download                       # fetch creditcard.csv into data/
    fraudbench run --experiment main          # strategy x model benchmark (resumable)
    fraudbench run --experiment ratio         # resampling-ratio sensitivity
    fraudbench run --experiment temporal      # random vs temporal split
    fraudbench analyze                        # figures + tables into reports/ and results/
    fraudbench report                         # reports/REPORT.md + README results block
    fraudbench all                            # everything above, in order
    fraudbench run -c configs/quick.yaml --set cv.n_splits=3

``python -m fraudbench ...`` works the same way.
"""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .config import load_config


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", "-c", default=None, help="YAML config (default: built-in defaults)")
    p.add_argument(
        "--set",
        dest="overrides",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="override config values, e.g. --set cv.n_splits=3 data.max_rows=50000",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fraudbench", description="Imbalance-strategy benchmark for fraud detection"
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    _common(sub.add_parser("download", help="download creditcard.csv"))
    p = sub.add_parser("run", help="run one experiment (finished fits are skipped)")
    _common(p)
    p.add_argument("--experiment", "-e", choices=["main", "ratio", "temporal"], default="main")
    _common(sub.add_parser("analyze", help="write figures and tables from saved results"))
    _common(sub.add_parser("report", help="write reports/REPORT.md and the README results block"))
    _common(sub.add_parser("all", help="download, run all experiments, analyze"))
    _common(
        sub.add_parser(
            "synthetic", help="write a small synthetic creditcard.csv (for trying the pipeline)"
        )
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    import matplotlib

    matplotlib.use("Agg")  # figures go to files only; no GUI windows from the CLI
    from . import experiments as E
    from .data import download, make_synthetic

    if args.command == "download":
        download(cfg.data.url, cfg.data.path)
        return 0
    if args.command == "synthetic":
        from pathlib import Path

        Path(cfg.data.path).parent.mkdir(parents=True, exist_ok=True)
        make_synthetic(seed=cfg.seed).to_csv(cfg.data.path, index=False)
        print(f"Synthetic data written to {cfg.data.path}")
        return 0

    if args.command == "report":  # needs only the saved results, not the dataset
        from .report import write_report

        print(f"Wrote {write_report(cfg)}")
        return 0

    cfg.out.mkdir(parents=True, exist_ok=True)
    cfg.save(cfg.out / "config_used.yaml")
    ds = E.get_data(cfg)
    if args.command == "run":
        _, summary = {"main": E.run_main, "ratio": E.run_ratio, "temporal": E.run_temporal}[
            args.experiment
        ](cfg, ds)
        _print_summary(summary)
    elif args.command == "analyze":
        E.analyze(cfg, ds)
    elif args.command == "all":
        _, summary = E.run_main(cfg, ds)
        E.run_ratio(cfg, ds)
        E.run_temporal(cfg, ds)
        E.analyze(cfg, ds)
        from .report import write_report

        print(f"Wrote {write_report(cfg)}")
        _print_summary(summary)
    return 0


def _print_summary(summary, n: int = 15) -> None:
    cols = [
        c
        for c in ("method", "cv_pr_auc", "test_pr_auc", "test_f1", "test_savings_cost_threshold")
        if c in summary
    ]
    print(summary[cols].head(n).to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    sys.exit(main())
