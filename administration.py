"""Утилиты для администрирования MLflow."""
import argparse
import os
from datetime import datetime, timedelta

import mlflow
from mlflow.tracking import MlflowClient


def get_client() -> MlflowClient:
    uri = os.environ.get("Идентификатор ресурса для трекинга MLflow", "http://localhost:5000")
    mlflow.set_tracking_uri(uri)
    return MlflowClient(tracking_uri=uri)


def list_experiments(args):
    client = get_client()
    experiments = client.search_experiments()
    print(f"{'ID':<8} {'Name':<30} {'Stage':<10} {'Runs'}")
    print("-" * 70)
    for exp in experiments:
        runs = client.search_runs(experiment_ids=[exp.experiment_id])
        print(f"{exp.experiment_id:<8} {exp.name:<30} {exp.lifecycle_stage:<10} {len(runs)}")


def compare_runs(args):
    client = get_client()
    runs = client.search_runs(
        experiment_ids=[args.experiment_id],
        order_by=[f"metrics.{args.metric} DESC"],
        max_results=args.top,
    )
    print(f"Top {args.top} runs by '{args.metric}':")
    print(f"{'Run ID':<35} {'Status':<12} {args.metric}")
    print("-" * 65)
    for run in runs:
        val = run.data.metrics.get(args.metric, "N/A")
        if isinstance(val, float):
            val = f"{val:.4f}"
        print(f"{run.info.run_id:<35} {run.info.status:<12} {val}")


def cleanup_runs(args):
    client = get_client()
    cutoff = datetime.now() - timedelta(days=args.older_than_days)
    cutoff_ms = int(cutoff.timestamp() * 1000)

    experiments = client.search_experiments()
    deleted = 0
    for exp in experiments:
        runs = client.search_runs(
            experiment_ids=[exp.experiment_id],
            filter_string=f"attributes.end_time < {cutoff_ms}",
        )
        for run in runs:
            client.delete_run(run.info.run_id)
            deleted += 1

    print(f"🗑️  Deleted {deleted} runs older than {args.older_than_days} days")


def main():
    parser = argparse.ArgumentParser(description="MLflow Administration")
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("list-experiments", help="List all experiments")

    cmp = subparsers.add_parser("compare", help="Compare top runs by metric")
    cmp.add_argument("--experiment-id", type=str, default="1")
    cmp.add_argument("--metric", type=str, default="mAP50")
    cmp.add_argument("--top", type=int, default=5)

    cln = subparsers.add_parser("cleanup", help="Delete old runs")
    cln.add_argument("--older-than-days", type=int, default=30, dest="older_than_days")

    args = parser.parse_args()
    {"list-experiments": list_experiments, "compare": compare_runs, "cleanup": cleanup_runs}[
        args.command
    ](args)


if __name__ == "__main__":
    main()