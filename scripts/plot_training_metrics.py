import argparse

import openpi.training.metrics as training_metrics

DEFAULT_METRICS_FILE = "/data2/chaijin/checkpoints/xtrainer_rightarm_3camera/xtrainer_rightarm_3camera_leshi_run1/metrics/metrics.csv"
DEFAULT_OUTPUT_DIR = "/data2/chaijin/checkpoints/xtrainer_rightarm_3camera/xtrainer_rightarm_3camera_leshi_run1/metrics/plots"


def _parse_key_value_pairs(pairs: list[str] | None) -> dict[str, str] | None:
    if not pairs:
        return None
    parsed: dict[str, str] = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"Expected KEY=VALUE format, got: {pair}")
        key, value = pair.split("=", 1)
        parsed[key.strip()] = value.strip()
    return parsed

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate scientific training plots from recorded metrics.")
    parser.add_argument("--metrics-file", default=DEFAULT_METRICS_FILE, help="Path to metrics.csv produced during training.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR,  help="Directory to store the generated plots.")
    parser.add_argument(
        "--metrics",
        nargs="*",
        default=["loss", "val_loss"],
        help="Specific metric names to plot, e.g. loss val_loss grad_norm param_norm.",
    )
    parser.add_argument(
        "--point-every-steps",
        type=int,
        default=100,
        help="Only keep one plotted point at least every N training steps.",
    )
    parser.add_argument(
        "--x-tick-step",
        type=int,
        default=2000,
        help="X-axis major tick spacing in training steps.",
    )
    parser.add_argument(
        "--y-tick-step",
        type=float,
        default=None,
        help="Y-axis major tick spacing.",
    )
    parser.add_argument(
        "--smoothing-window",
        type=int,
        default=5,
        help="Moving average window size. Set to 1 or omit to disable smoothing.",
    )
    parser.add_argument("--dpi", type=int, default=240, help="Figure DPI.")
    parser.add_argument(
        "--formats",
        nargs="+",
        default=["png", "pdf"],
        help="Output formats, for example: png pdf svg.",
    )
    parser.add_argument(
        "--chart-type",
        choices=["line", "scatter", "line+scatter", "area", "step"],
        default="line+scatter",
        help="Chart type used for metric time-series.",
    )
    parser.add_argument(
        "--style",
        default="seaborn-v0_8-whitegrid",
        help="Matplotlib style name.",
    )
    parser.add_argument(
        "--metric-colors",
        nargs="*",
        default=None,
        help="Optional metric color overrides in KEY=#RRGGBB format, e.g. loss=#1f77b4 val_loss=#d62728.",
    )
    parser.add_argument(
        "--metric-markers",
        nargs="*",
        default=None,
        help="Optional metric marker overrides in KEY=MARKER format, e.g. loss=o val_loss=s.",
    )
    parser.add_argument("--line-width", type=float, default=1.8, help="Line width for plotted curves.")
    parser.add_argument("--marker-size", type=float, default=14.0, help="Marker size for plotted points.")
    parser.add_argument("--alpha", type=float, default=0.85, help="Alpha transparency for plotted points or fills.")
    parser.add_argument("--fig-width", type=float, default=8.0, help="Figure width in inches.")
    parser.add_argument("--fig-height", type=float, default=4.8, help="Figure height in inches.")
    parser.add_argument(
        "--summary-formats",
        nargs="+",
        default=["json", "md"],
        help="Summary report formats to generate, e.g. json md.",
    )
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Disable summary report generation.",
    )
    parser.add_argument(
        "--no-dashboard",
        action="store_true",
        help="Disable combined dashboard plot generation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metric_colors = _parse_key_value_pairs(args.metric_colors)
    metric_markers = _parse_key_value_pairs(args.metric_markers)
    saved_files = training_metrics.generate_metric_plots(
        args.metrics_file,
        args.output_dir,
        metrics=args.metrics,
        point_every_steps=args.point_every_steps,
        x_tick_step=args.x_tick_step,
        y_tick_step=args.y_tick_step,
        smoothing_window=args.smoothing_window,
        dpi=args.dpi,
        formats=tuple(args.formats),
        chart_type=args.chart_type,
        style_name=args.style,
        colors=metric_colors,
        markers=metric_markers,
        line_width=args.line_width,
        marker_size=args.marker_size,
        alpha=args.alpha,
        figsize=(args.fig_width, args.fig_height),
        include_dashboard=not args.no_dashboard,
    )

    if not args.no_summary:
        saved_files.extend(
            training_metrics.save_summary_report(
                args.metrics_file,
                args.output_dir,
                smoothing_window=args.smoothing_window,
                formats=tuple(args.summary_formats),
            )
        )

    for path in saved_files:
        print(path)


if __name__ == "__main__":
    main()