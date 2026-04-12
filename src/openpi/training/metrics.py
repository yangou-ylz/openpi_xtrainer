from __future__ import annotations

import csv
import dataclasses
import json
import logging
from pathlib import Path
import time
from typing import Any

import numpy as np


LOGGER = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class PlotStyleConfig:
    chart_type: str = "line+scatter"
    style: str = "seaborn-v0_8-whitegrid"
    figsize: tuple[float, float] = (8.0, 4.8)
    line_width: float = 1.8
    marker_size: float = 14.0
    alpha: float = 0.85
    dpi: int = 200
    formats: tuple[str, ...] = ("png", "pdf")
    colors: dict[str, str] | None = None
    markers: dict[str, str] | None = None


@dataclasses.dataclass(frozen=True)
class MetricSummary:
    metric: str
    split: str
    count: int
    start_step: int
    end_step: int
    start_value: float
    end_value: float
    min_value: float
    min_step: int
    max_value: float
    max_step: int
    abs_change: float
    relative_change_pct: float | None
    slope_per_1k_steps: float
    mean_value: float
    std_value: float

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class MetricsWriter:
    def __init__(self, output_path: str | Path):
        self._output_path = Path(output_path)
        self._output_path.parent.mkdir(parents=True, exist_ok=True)
        self._fieldnames = ["timestamp", "step", "split", "metric", "value"]
        self._seen_keys: set[tuple[int, str, str]] = set()

        if self._output_path.exists():
            with self._output_path.open("r", encoding="utf-8", newline="") as file:
                reader = csv.DictReader(file)
                for row in reader:
                    self._seen_keys.add((int(row["step"]), row["split"], row["metric"]))
        else:
            with self._output_path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=self._fieldnames)
                writer.writeheader()

    @property
    def output_path(self) -> Path:
        return self._output_path

    def write(self, *, step: int, split: str, metrics: dict[str, Any]) -> None:
        timestamp = time.time()
        rows = []
        for metric_name, metric_value in sorted(metrics.items()):
            record_key = (int(step), split, metric_name)
            if record_key in self._seen_keys:
                continue

            value = float(np.asarray(metric_value))
            rows.append(
                {
                    "timestamp": f"{timestamp:.6f}",
                    "step": int(step),
                    "split": split,
                    "metric": metric_name,
                    "value": f"{value:.10f}",
                }
            )
            self._seen_keys.add(record_key)

        if not rows:
            return

        with self._output_path.open("a", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=self._fieldnames)
            writer.writerows(rows)


def load_detailed_metric_series(metrics_path: str | Path) -> dict[str, dict[str, Any]]:
    metrics_path = Path(metrics_path)
    series: dict[str, dict[str, Any]] = {}
    with metrics_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            metric_name = row["metric"]
            entry = series.setdefault(metric_name, {"split": row["split"], "points": []})
            entry["points"].append((int(row["step"]), float(row["value"])))

    for metric_name in series:
        series[metric_name]["points"].sort(key=lambda item: item[0])
    return series


def load_metric_series(metrics_path: str | Path) -> dict[str, list[tuple[int, float]]]:
    detailed = load_detailed_metric_series(metrics_path)
    return {metric_name: entry["points"] for metric_name, entry in detailed.items()}


def subsample_series_by_step_gap(series: list[tuple[int, float]], step_gap: int | None) -> list[tuple[int, float]]:
    if step_gap is None or step_gap <= 0 or len(series) <= 2:
        return series

    selected = [series[0]]
    last_step = series[0][0]
    for step, value in series[1:-1]:
        if step - last_step >= step_gap:
            selected.append((step, value))
            last_step = step

    if series[-1] != selected[-1]:
        selected.append(series[-1])
    return selected


def smooth_series(series: list[tuple[int, float]], window: int | None) -> list[tuple[int, float]]:
    if window is None or window <= 1 or len(series) < window:
        return series

    steps = np.asarray([step for step, _ in series], dtype=np.int64)
    values = np.asarray([value for _, value in series], dtype=np.float64)
    kernel = np.ones(window, dtype=np.float64) / window
    smoothed_values = np.convolve(values, kernel, mode="valid")
    smoothed_steps = steps[window - 1 :]
    return list(zip(smoothed_steps.tolist(), smoothed_values.tolist(), strict=True))


def summarize_series(metric_name: str, split: str, series: list[tuple[int, float]]) -> MetricSummary:
    if not series:
        raise ValueError(f"Cannot summarize empty series for {metric_name}")

    steps = np.asarray([step for step, _ in series], dtype=np.int64)
    values = np.asarray([value for _, value in series], dtype=np.float64)
    start_value = float(values[0])
    end_value = float(values[-1])
    abs_change = end_value - start_value
    relative_change_pct = None if abs(start_value) < 1e-12 else abs_change / abs(start_value) * 100.0
    span_steps = max(1, int(steps[-1] - steps[0]))
    slope_per_1k_steps = abs_change / span_steps * 1000.0
    min_index = int(np.argmin(values))
    max_index = int(np.argmax(values))

    return MetricSummary(
        metric=metric_name,
        split=split,
        count=len(series),
        start_step=int(steps[0]),
        end_step=int(steps[-1]),
        start_value=start_value,
        end_value=end_value,
        min_value=float(values[min_index]),
        min_step=int(steps[min_index]),
        max_value=float(values[max_index]),
        max_step=int(steps[max_index]),
        abs_change=abs_change,
        relative_change_pct=relative_change_pct,
        slope_per_1k_steps=slope_per_1k_steps,
        mean_value=float(np.mean(values)),
        std_value=float(np.std(values)),
    )


def build_metric_summaries(metrics_path: str | Path, *, smoothing_window: int | None = None) -> dict[str, MetricSummary]:
    detailed = load_detailed_metric_series(metrics_path)
    summaries: dict[str, MetricSummary] = {}
    for metric_name, entry in detailed.items():
        series = smooth_series(entry["points"], smoothing_window)
        summaries[metric_name] = summarize_series(metric_name, entry["split"], series)
    return summaries


def generate_reference_conclusions(
    summaries: dict[str, MetricSummary],
    detailed_series: dict[str, dict[str, Any]],
) -> list[str]:
    conclusions: list[str] = []

    if "loss" in summaries:
        train_summary = summaries["loss"]
        if train_summary.end_value < train_summary.start_value:
            conclusions.append(
                f"Train loss is trending downward overall ({train_summary.start_value:.4f} -> {train_summary.end_value:.4f}), which indicates the optimizer is still making progress."
            )
        else:
            conclusions.append(
                f"Train loss is not improving overall ({train_summary.start_value:.4f} -> {train_summary.end_value:.4f}); learning rate, batch size, or data quality should be reviewed."
            )

    if "val_loss" in summaries:
        val_summary = summaries["val_loss"]
        conclusions.append(
            f"Best validation loss is {val_summary.min_value:.4f} at step {val_summary.min_step}; this step is the primary reference point for selecting the best-performing checkpoint."
        )

    if "loss" in summaries and "val_loss" in summaries:
        train_summary = summaries["loss"]
        val_summary = summaries["val_loss"]
        if val_summary.end_value > val_summary.min_value * 1.05 and train_summary.end_value < train_summary.start_value:
            conclusions.append(
                "Validation loss has rebounded while training loss continues to fall, which is a standard overfitting signal. Prefer a checkpoint near the minimum validation loss rather than the final checkpoint."
            )
        elif val_summary.end_value <= val_summary.min_value * 1.03:
            conclusions.append(
                "Validation loss remains close to its best value, so the run currently looks stable rather than strongly overfit."
            )

        shared_steps = sorted(
            set(step for step, _ in detailed_series["loss"]["points"]) & set(step for step, _ in detailed_series["val_loss"]["points"])
        )
        if shared_steps:
            train_map = dict(detailed_series["loss"]["points"])
            val_map = dict(detailed_series["val_loss"]["points"])
            final_step = shared_steps[-1]
            gap = val_map[final_step] - train_map[final_step]
            conclusions.append(
                f"At the latest shared evaluation step {final_step}, the generalization gap (val_loss - train_loss) is {gap:.4f}."
            )

    if "grad_norm" in summaries:
        grad_summary = summaries["grad_norm"]
        conclusions.append(
            f"Gradient norm ranges from {grad_summary.min_value:.4f} to {grad_summary.max_value:.4f}; monitor for sudden spikes if training later becomes unstable."
        )

    return conclusions


def save_summary_report(
    metrics_path: str | Path,
    output_dir: str | Path,
    *,
    smoothing_window: int | None = None,
    formats: tuple[str, ...] = ("json", "md"),
) -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    detailed = load_detailed_metric_series(metrics_path)
    summaries = build_metric_summaries(metrics_path, smoothing_window=smoothing_window)
    conclusions = generate_reference_conclusions(summaries, detailed)

    payload = {
        "metrics_file": str(Path(metrics_path)),
        "summaries": {metric: summary.to_dict() for metric, summary in summaries.items()},
        "reference_conclusions": conclusions,
    }

    saved_files: list[Path] = []
    if "json" in formats:
        json_path = output_dir / "summary.json"
        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        saved_files.append(json_path)

    if "md" in formats:
        lines = ["# Training Summary", "", f"Metrics file: {Path(metrics_path)}", "", "## Metric Summary", ""]
        for metric, summary in summaries.items():
            lines += [
                f"### {metric}",
                f"- Split: {summary.split}",
                f"- Start: step {summary.start_step}, value {summary.start_value:.4f}",
                f"- End: step {summary.end_step}, value {summary.end_value:.4f}",
                f"- Best: step {summary.min_step}, value {summary.min_value:.4f}",
                f"- Worst: step {summary.max_step}, value {summary.max_value:.4f}",
                f"- Change: {summary.abs_change:.4f}",
                "",
            ]

        lines += ["## Reference Conclusions", ""]
        for conclusion in conclusions:
            lines.append(f"- {conclusion}")

        md_path = output_dir / "summary.md"
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        saved_files.append(md_path)

    return saved_files


def _import_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        from matplotlib import ticker
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required to generate training plots. Install it first, for example with `uv sync --group dev`."
        ) from exc
    return plt, ticker


def _metric_label(metric_name: str) -> str:
    return {
        "loss": "Train Loss",
        "val_loss": "Validation Loss",
        "grad_norm": "Gradient Norm",
        "param_norm": "Parameter Norm",
    }.get(metric_name, metric_name.replace("_", " ").title())


def _metric_color(metric_name: str, color_overrides: dict[str, str] | None = None) -> str:
    default_colors = {
        "loss": "#1f77b4",
        "val_loss": "#d62728",
        "grad_norm": "#2ca02c",
        "param_norm": "#9467bd",
    }
    if color_overrides and metric_name in color_overrides:
        return color_overrides[metric_name]
    return default_colors.get(metric_name, "#4c4c4c")


def _metric_marker(metric_name: str, marker_overrides: dict[str, str] | None = None) -> str:
    default_markers = {
        "loss": "o",
        "val_loss": "s",
        "grad_norm": "^",
        "param_norm": "D",
    }
    if marker_overrides and metric_name in marker_overrides:
        return marker_overrides[metric_name]
    return default_markers.get(metric_name, "o")


def _set_axis_locator_if_reasonable(ax, axis: str, tick_step: int | float | None, ticker, values: list[float] | list[int]) -> None:
    if tick_step is None or tick_step <= 0 or len(values) < 2:
        return

    data_min = min(values)
    data_max = max(values)
    span = data_max - data_min
    if span <= 0:
        return

    approx_ticks = span / tick_step
    if approx_ticks > 200:
        LOGGER.info("Skipping manual %s-axis tick step %s because it would create too many ticks (%.0f)", axis, tick_step, approx_ticks)
        return

    locator = ticker.MultipleLocator(tick_step)
    if axis == "x":
        ax.xaxis.set_major_locator(locator)
    else:
        ax.yaxis.set_major_locator(locator)


def _draw_series(ax, steps, values, *, chart_type: str, color: str, marker: str, style: PlotStyleConfig, label: str | None = None):
    if chart_type == "line":
        ax.plot(steps, values, linewidth=style.line_width, color=color, label=label)
        return
    if chart_type == "scatter":
        ax.scatter(steps, values, s=style.marker_size, color=color, alpha=style.alpha, marker=marker, label=label)
        return
    if chart_type == "area":
        ax.plot(steps, values, linewidth=style.line_width, color=color, label=label)
        ax.fill_between(steps, values, color=color, alpha=0.18)
        return
    if chart_type == "step":
        ax.step(steps, values, where="post", linewidth=style.line_width, color=color, label=label)
        ax.scatter(steps, values, s=style.marker_size * 0.7, color=color, alpha=style.alpha, marker=marker)
        return

    ax.plot(steps, values, linewidth=style.line_width, color=color, label=label)
    ax.scatter(steps, values, s=style.marker_size, color=color, alpha=style.alpha, marker=marker)


def _save_figure(fig, output_dir: Path, stem: str, formats: tuple[str, ...], dpi: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(output_dir / f"{stem}.{fmt}", dpi=dpi, bbox_inches="tight")


def generate_metric_plots(
    metrics_path: str | Path,
    output_dir: str | Path,
    *,
    metrics: list[str] | None = None,
    point_every_steps: int | None = None,
    x_tick_step: int | None = None,
    y_tick_step: float | None = None,
    smoothing_window: int | None = None,
    dpi: int = 200,
    formats: tuple[str, ...] = ("png", "pdf"),
    chart_type: str = "line+scatter",
    style_name: str = "seaborn-v0_8-whitegrid",
    colors: dict[str, str] | None = None,
    markers: dict[str, str] | None = None,
    line_width: float = 1.8,
    marker_size: float = 14.0,
    alpha: float = 0.85,
    figsize: tuple[float, float] = (8.0, 4.8),
    include_dashboard: bool = True,
) -> list[Path]:
    plt, ticker = _import_matplotlib()
    output_dir = Path(output_dir)
    detailed = load_detailed_metric_series(metrics_path)
    all_series = {metric_name: entry["points"] for metric_name, entry in detailed.items()}
    if not all_series:
        raise ValueError(f"No metrics found in {metrics_path}")

    target_metrics = metrics or [metric for metric in ["loss", "val_loss", "grad_norm", "param_norm"] if metric in all_series]
    saved_files: list[Path] = []
    plot_style = PlotStyleConfig(
        chart_type=chart_type,
        style=style_name,
        figsize=figsize,
        line_width=line_width,
        marker_size=marker_size,
        alpha=alpha,
        dpi=dpi,
        formats=formats,
        colors=colors,
        markers=markers,
    )

    plt.style.use(plot_style.style)

    for metric_name in target_metrics:
        if metric_name not in all_series:
            continue

        series = subsample_series_by_step_gap(all_series[metric_name], point_every_steps)
        series = smooth_series(series, smoothing_window)
        steps = [step for step, _ in series]
        values = [value for _, value in series]
        color = _metric_color(metric_name, plot_style.colors)
        marker = _metric_marker(metric_name, plot_style.markers)

        fig, ax = plt.subplots(figsize=plot_style.figsize)
        _draw_series(
            ax,
            steps,
            values,
            chart_type=plot_style.chart_type,
            color=color,
            marker=marker,
            style=plot_style,
        )
        ax.set_title(_metric_label(metric_name), fontsize=14)
        ax.set_xlabel("Training Step", fontsize=12)
        ax.set_ylabel(_metric_label(metric_name), fontsize=12)
        ax.tick_params(axis="both", labelsize=10)
        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        _set_axis_locator_if_reasonable(ax, "x", x_tick_step, ticker, steps)
        _set_axis_locator_if_reasonable(ax, "y", y_tick_step, ticker, values)

        stem = metric_name
        _save_figure(fig, output_dir, stem, plot_style.formats, plot_style.dpi)
        for fmt in plot_style.formats:
            saved_files.append(output_dir / f"{stem}.{fmt}")
        plt.close(fig)

    if "loss" in all_series or "val_loss" in all_series:
        fig, ax = plt.subplots(figsize=plot_style.figsize)
        has_any_series = False
        for metric_name in ("loss", "val_loss"):
            if metric_name not in all_series:
                continue
            series = subsample_series_by_step_gap(all_series[metric_name], point_every_steps)
            series = smooth_series(series, smoothing_window)
            steps = [step for step, _ in series]
            values = [value for _, value in series]
            color = _metric_color(metric_name, plot_style.colors)
            marker = _metric_marker(metric_name, plot_style.markers)
            _draw_series(
                ax,
                steps,
                values,
                chart_type=plot_style.chart_type,
                color=color,
                marker=marker,
                style=plot_style,
                label=_metric_label(metric_name),
            )
            has_any_series = True

        if has_any_series:
            ax.set_title("Train vs Validation Loss", fontsize=14)
            ax.set_xlabel("Training Step", fontsize=12)
            ax.set_ylabel("Loss", fontsize=12)
            ax.tick_params(axis="both", labelsize=10)
            ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.legend(frameon=False, fontsize=11)
            _set_axis_locator_if_reasonable(ax, "x", x_tick_step, ticker, steps)
            _set_axis_locator_if_reasonable(ax, "y", y_tick_step, ticker, values)
            stem = "loss_overview"
            _save_figure(fig, output_dir, stem, plot_style.formats, plot_style.dpi)
            for fmt in plot_style.formats:
                saved_files.append(output_dir / f"{stem}.{fmt}")
        plt.close(fig)

    if include_dashboard and target_metrics:
        rows = int(np.ceil(len(target_metrics) / 2))
        cols = 2 if len(target_metrics) > 1 else 1
        fig, axes = plt.subplots(rows, cols, figsize=(plot_style.figsize[0] * cols / 1.2, plot_style.figsize[1] * rows))
        axes_array = np.atleast_1d(axes).reshape(rows, cols)
        flat_axes = axes_array.flatten()
        for ax, metric_name in zip(flat_axes, target_metrics, strict=False):
            if metric_name not in all_series:
                ax.axis("off")
                continue
            series = subsample_series_by_step_gap(all_series[metric_name], point_every_steps)
            series = smooth_series(series, smoothing_window)
            steps = [step for step, _ in series]
            values = [value for _, value in series]
            color = _metric_color(metric_name, plot_style.colors)
            marker = _metric_marker(metric_name, plot_style.markers)
            _draw_series(
                ax,
                steps,
                values,
                chart_type=plot_style.chart_type,
                color=color,
                marker=marker,
                style=plot_style,
            )
            ax.set_title(_metric_label(metric_name), fontsize=12)
            ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
        for ax in flat_axes[len(target_metrics) :]:
            ax.axis("off")
        fig.suptitle("Training Metric Dashboard", fontsize=16)
        fig.tight_layout()
        stem = "dashboard"
        _save_figure(fig, output_dir, stem, plot_style.formats, plot_style.dpi)
        for fmt in plot_style.formats:
            saved_files.append(output_dir / f"{stem}.{fmt}")
        plt.close(fig)

    LOGGER.info("Generated %d plot files in %s", len(saved_files), output_dir)
    return saved_files
