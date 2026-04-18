#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from plotly.subplots import make_subplots
import plotly.graph_objects as go


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot local metrics.jsonl for a Psi0 real-data training run.")
    parser.add_argument("--run-dir", required=True, help="Training run directory produced by scripts/train.py.")
    return parser.parse_args()


def load_metrics(metrics_path: Path) -> list[dict]:
    records = []
    with metrics_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    if not records:
        raise ValueError(f"No metric rows were found in {metrics_path}")
    return records


def write_csv(records: list[dict], csv_path: Path) -> None:
    fieldnames = sorted({key for record in records for key in record.keys()})
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(record)


def series(records: list[dict], key: str) -> tuple[list[int], list[float]]:
    xs, ys = [], []
    for record in records:
        if key not in record:
            continue
        value = record[key]
        if value is None:
            continue
        xs.append(int(record["step"]))
        ys.append(float(value))
    return xs, ys


def latest_metric(records: list[dict], key: str) -> float | None:
    for record in reversed(records):
        if key in record and record[key] is not None:
            return float(record[key])
    return None


def best_metric(records: list[dict], key: str) -> float | None:
    values = [float(record[key]) for record in records if key in record and record[key] is not None]
    return min(values) if values else None


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    metrics_path = run_dir / "metrics.jsonl"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Could not find metrics file: {metrics_path}")

    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    records = load_metrics(metrics_path)
    write_csv(records, plots_dir / "metrics.csv")

    train_loss_x, train_loss_y = series(records, "train/loss")
    eval_loss_x, eval_loss_y = series(records, "eval/loss")
    lr_x, lr_y = series(records, "train/lr_act")
    eval_arm_x, eval_arm_y = series(records, "eval/err_l1_arm_joints")
    eval_hand_x, eval_hand_y = series(records, "eval/err_l1_hand_joints")
    eval_rpy_x, eval_rpy_y = series(records, "eval/err_l1_torso_rpy")

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=("Loss", "Learning Rate", "Validation Joint Errors", "Validation Torso Error"),
    )
    fig.add_trace(
        go.Scatter(
            x=train_loss_x,
            y=train_loss_y,
            mode="lines",
            name="train/loss",
            line=dict(color="#0f4c81", width=3),
        ),
        row=1,
        col=1,
    )
    if eval_loss_x:
        fig.add_trace(
            go.Scatter(
                x=eval_loss_x,
                y=eval_loss_y,
                mode="lines+markers",
                name="eval/loss",
                line=dict(color="#c04c4c", width=3),
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=lr_x,
            y=lr_y,
            mode="lines",
            name="train/lr_act",
            line=dict(color="#2f855a", width=3),
        ),
        row=1,
        col=2,
    )

    if eval_arm_x:
        fig.add_trace(
            go.Scatter(
                x=eval_arm_x,
                y=eval_arm_y,
                mode="lines+markers",
                name="eval/err_l1_arm_joints",
                line=dict(color="#805ad5", width=3),
            ),
            row=2,
            col=1,
        )
    if eval_hand_x:
        fig.add_trace(
            go.Scatter(
                x=eval_hand_x,
                y=eval_hand_y,
                mode="lines+markers",
                name="eval/err_l1_hand_joints",
                line=dict(color="#dd6b20", width=3),
            ),
            row=2,
            col=1,
        )
    if eval_rpy_x:
        fig.add_trace(
            go.Scatter(
                x=eval_rpy_x,
                y=eval_rpy_y,
                mode="lines+markers",
                name="eval/err_l1_torso_rpy",
                line=dict(color="#b83280", width=3),
            ),
            row=2,
            col=2,
        )

    fig.update_layout(
        title=run_dir.name,
        height=900,
        width=1400,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    fig.update_xaxes(title_text="Step")
    fig.update_yaxes(title_text="Loss", row=1, col=1)
    fig.update_yaxes(title_text="LR", row=1, col=2)
    fig.update_yaxes(title_text="L1 Error", row=2, col=1)
    fig.update_yaxes(title_text="L1 Error", row=2, col=2)
    fig.write_html(plots_dir / "metrics.html", include_plotlyjs="cdn")

    summary = {
        "run_dir": str(run_dir),
        "final_step": int(max(record["step"] for record in records)),
        "final_train_loss": latest_metric(records, "train/loss"),
        "final_eval_loss": latest_metric(records, "eval/loss"),
        "best_eval_loss": best_metric(records, "eval/loss"),
        "final_train_lr": latest_metric(records, "train/lr_act"),
        "final_eval_err_l1_arm_joints": latest_metric(records, "eval/err_l1_arm_joints"),
        "final_eval_err_l1_hand_joints": latest_metric(records, "eval/err_l1_hand_joints"),
        "final_eval_err_l1_torso_rpy": latest_metric(records, "eval/err_l1_torso_rpy"),
    }
    with (plots_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=True)


if __name__ == "__main__":
    main()
