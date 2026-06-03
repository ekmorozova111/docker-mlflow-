"""
MLOps-конвейер (пайплайн) для YOLO11s с интеграцией MLflow и MinIO

"""
import argparse
import os
import sys
import json
import yaml
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

import mlflow
import numpy as np
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).parent.resolve()


def compute_file_hash(filepath: Path) -> str:
    if not filepath.exists():
        return "missing"
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def find_latest_checkpoint(search_dir: Path) -> Optional[Path]:
    if not search_dir.exists():
        return None
    candidates = []
    for ckpt in search_dir.rglob("weights/last.pt"):
        if ckpt.exists() and ckpt.stat().st_size > 1024 * 1024:  # Ignore empty/corrupt files (<1MB)
            candidates.append((ckpt.stat().st_mtime, ckpt))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def generate_reproducibility_record(config: dict, data_path: Path, model_path: str, run_id: str, is_resume: bool,
                                    original_run_id: str) -> Dict:
    return {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(),
        "code_commit": os.environ.get("GIT_COMMIT", "unknown"),
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "config": config,
        "data": {"path": str(data_path.resolve()), "hash": compute_file_hash(data_path)},
        "model": {"source": model_path,
                  "hash": compute_file_hash(Path(model_path)) if Path(model_path).suffix == ".pt" and Path(
                      model_path).exists() else "pretrained"},
        "random_seeds": {"python": os.environ.get("PYTHONHASHSEED"), "numpy": int(np.random.get_state()[1][0]),
                         "torch": torch.initial_seed()},
        "resume_info": {"is_resume": is_resume, "original_run_id": original_run_id} if is_resume else None
    }


def log_artifacts_to_mlflow(save_dir: Path, mlflow_available: bool = True) -> List[str]:
    logged = []
    if not mlflow_available: return logged

    artifacts = [
        ("weights/best.pt", "model", "best.pt"),
        ("weights/last.pt", "model/checkpoints", "last.pt"),
        ("results.csv", "metrics", "results.csv"),
        ("confusion_matrix.png", "visualizations", "confusion_matrix.png"),
        ("PR_curve.png", "visualizations", "PR_curve.png"),
        ("F1_curve.png", "visualizations", "F1_curve.png"),
        ("val_batch0_pred.jpg", "samples", "val_batch0_pred.jpg"),
    ]

    for rel_path, art_path, name in artifacts:
        fp = save_dir / rel_path
        if fp.exists():
            try:
                mlflow.log_artifact(str(fp), artifact_path=art_path)
                logged.append(name)
            except Exception as e:
                print(f"⚠️  Failed to log {name}: {e}")
    return logged


def main():
    parser = argparse.ArgumentParser(description="MLOps Pipeline for YOLO11s")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--model", type=str, default="yolo11s.pt")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--skip-mlflow", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-path", type=str)
    parser.add_argument("--original-run-id", type=str, default=None)
    args = parser.parse_args()

    
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)

    # загрузила конфигурацию
    with open(PROJECT_ROOT / args.config) as f:
        config = yaml.safe_load(f)
    train_cfg = config.get("training", {})

    # ✅ использовала абсолютные пути (предотвращение баги с вложенными директориями в YOLO)
    data_path = (PROJECT_ROOT / args.data).resolve()
    project_dir = (PROJECT_ROOT / "runs" / "mlops").resolve()

    is_resume = args.resume or args.resume_path is not None
    checkpoint_path = None
    model_source = args.model

    if is_resume:
        if args.resume_path:
            checkpoint_path = Path(args.resume_path).resolve()
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"❌ Checkpoint not found: {checkpoint_path}")
        else:
            checkpoint_path = find_latest_checkpoint(project_dir)
            if checkpoint_path is None:
                raise FileNotFoundError("❌ No valid last.pt found. Use --resume-path or train fresh.")

        model_source = str(checkpoint_path)
        print(f"🔄 Resuming from: {checkpoint_path}")
    else:
        print(f"🚀 Fresh training with: {model_source}")

    # настройка MLflow
    mlflow_available = not args.skip_mlflow
    if mlflow_available:
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"))
        mlflow.set_experiment(config.get("mlflow", {}).get("experiment_name", "yolo11s-mlops"))

    run_name = args.run_name or (
        f"{data_path.stem}-resumed" if is_resume else
        f"yolo11s-{data_path.stem}-{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )

    print(f"📊 MLflow: {'✅' if mlflow_available else '❌'} | 🎲 Seed: {args.seed} | 📁 Project: {project_dir}")

    if mlflow_available:
        with mlflow.start_run(run_name=run_name) as run:
            run_id = run.info.run_id
            print(f"📝 MLflow Run ID: {run_id}")

            mlflow.log_params({
                "model_source": model_source,
                "data": str(data_path),
                "epochs": train_cfg.get("epochs", 100),
                "batch": train_cfg.get("batch", 16),
                "imgsz": train_cfg.get("imgsz", 640),
                "seed": args.seed,
                "device": train_cfg.get("device", "0"),
                "is_resume": is_resume,
                "original_run_id": args.original_run_id or "N/A"
            })

            # отключила встроенный MLflow в YOLO
            from ultralytics import settings
            settings.update({"mlflow": False})

            # ✅ запуск обучения модели
            model = YOLO(model_source)

            # построила kwargs 
            train_kwargs = {
                "data": str(data_path),
                "epochs": train_cfg.get("epochs", 100),
                "batch": train_cfg.get("batch", 16),
                "imgsz": train_cfg.get("imgsz", 640),
                "project": str(project_dir),  # Absolute path prevents nesting
                "name": run_name,
                "exist_ok": True,
                "verbose": True,
                "device": train_cfg.get("device", "0"),
                "workers": 0 if os.name == "nt" else 8,
                "seed": args.seed,
            }

            # возобновление обучения модели YOLO
            if is_resume:
                train_kwargs["resume"] = str(checkpoint_path)
            else:
                train_kwargs["model"] = model_source

            results = model.train(**train_kwargs)

            # расчет метрик при возобновлении обучения
            if hasattr(results, "results_dict"):
                prefix = "resumed_" if is_resume else ""
                for k, v in results.results_dict.items():
                    if isinstance(v, (int, float)):
                        mlflow.log_metric(f"{prefix}{k.replace('/', '_').replace(' ', '_')}", float(v))

            # сохранила файлы эксперимента
            save_dir = Path(results.save_dir).resolve()
            logged = log_artifacts_to_mlflow(save_dir)
            print(f"✅ Logged artifacts: {', '.join(logged)}")

            # воспроизвела данные
            repro = generate_reproducibility_record(train_cfg, data_path, model_source, run_id, is_resume,
                                                    args.original_run_id)
            with open(save_dir / "reproducibility.json", "w") as f:
                json.dump(repro, f, indent=2, default=str)
            mlflow.log_artifact(str(save_dir / "reproducibility.json"), artifact_path="reproducibility")

            card = f"# Data Card\nRun: {run_id}\nResume: {is_resume}\nData: {data_path}\nClasses: {train_cfg.get('names', {})}"
            with open(save_dir / "data_card.md", "w") as f:
                f.write(card)
            mlflow.log_artifact(str(save_dir / "data_card.md"), artifact_path="documentation")

            print(f"🏁 Training complete | Run ID: {run_id}")
            return run_id

    else:
        print("⚠️  Offline mode")
        from ultralytics import settings
        settings.update({"mlflow": False})
        model = YOLO(model_source)
        train_kwargs = {"data": str(data_path), "project": str(project_dir), "name": run_name, "exist_ok": True,
                        "verbose": True, "workers": 0 if os.name == "nt" else 8, "seed": args.seed}
        if is_resume:
            train_kwargs["resume"] = str(checkpoint_path)
        else:
            train_kwargs["model"] = model_source
        results = model.train(**train_kwargs)
        print(f"🏁 Training complete (offline) | {results.save_dir}")


if __name__ == "__main__":
    main()