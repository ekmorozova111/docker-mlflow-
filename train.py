"""Скрипт обучения LO11s с трассировкой MLflow, поддержкой возобновления и исправлениями путей."""
import argparse
import os
import sys
from pathlib import Path
from datetime import datetime

import mlflow
import yaml
from ultralytics import YOLO


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def normalize_path(path_str: str) -> str:
    """преобразую любые пути в формат с прямым прямым слэшем для единообразия в MLflow."""
    if not path_str:
        return path_str
    return Path(path_str).as_posix()


def resolve_path(path_str: str, base_dir: Path = None) -> Path:
    """
    преобразовала пути в абсолютный объект Path. Обработала относительные пути, разделители Windows и нормализацию для MLflow.
    """
    if not path_str:
        return Path()

    path = Path(path_str)

    # если путь уже абсолютный, вернуть как есть
    if path.is_absolute():
        return path.resolve()

    # если путь относительный, разрешить его относительно base_dir 
    base = base_dir or Path.cwd()
    return (base / path).resolve()


def find_last_checkpoint(project: str = "runs", experiment_name: str = None) -> Path | None:
    """Нашла чекпоинт last.pt в каталоге runs."""
    project_path = Path(project).resolve()
    if not project_path.exists():
        return None

    candidates = []

    # проверила конкретную папку эксперимента
    if experiment_name:
        exp_path = project_path / experiment_name
        if exp_path.exists():
            last_pt = exp_path / "weights" / "last.pt"
            if last_pt.exists():
                candidates.append((last_pt.stat().st_mtime, last_pt))

    # искала во всех подкаталогах
    for last_pt in project_path.rglob("weights/last.pt"):
        if last_pt.exists():
            candidates.append((last_pt.stat().st_mtime, last_pt))

    if not candidates:
        return None

    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def main():
    parser = argparse.ArgumentParser(description="Train YOLO11s with MLflow tracing")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config YAML")
    parser.add_argument("--model", type=str, default=None, help="Override model name or path to last.pt")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--batch", type=int, default=None, help="Override batch size")
    parser.add_argument("--imgsz", type=int, default=None, help="Override image size")
    parser.add_argument("--data", type=str, default=None, help="Override dataset YAML path")
    parser.add_argument("--run-name", type=str, default=None, help="MLflow run name")
    parser.add_argument("--resume", action="store_true", help="Resume training from last.pt checkpoint")
    parser.add_argument("--resume-path", type=str, default=None, help="Explicit path to last.pt to resume from")
    parser.add_argument("--mlflow-run-id", type=str, default=None, help="Continue logging to existing MLflow run")

    args = parser.parse_args()

    # загрузила базовую конфигурацию
    cfg = load_config(args.config)
    train_cfg = cfg.get("training", {})

    # получила корневой каталог проекта для разрешения путей n
    project_root = Path(__file__).parent.resolve()

    # параметры командной строки имеют приоритет — разрешите все пути надлежащим образом
    model_name = args.model or train_cfg.get("model", "yolo11s.pt")

    # ✅ разрешать путь к модели только в том случае, если это не имя предобученной модели
    if model_name not in ["yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolo11l.pt", "yolo11x.pt"]:
        model_name = str(resolve_path(model_name, project_root).as_posix())

    epochs = args.epochs or train_cfg.get("epochs", 100)
    batch = args.batch or train_cfg.get("batch", 16)
    imgsz = args.imgsz or train_cfg.get("imgsz", 640)

    # ✅ корректно преобразовала путь к данным
    data_path = args.data or train_cfg.get("data", "data/dataset.yaml")
    data_path = str(resolve_path(data_path, project_root).as_posix())

    run_name = args.run_name or train_cfg.get("name", f"yolo11s-{Path(data_path).stem}")

    # ✅ указываю корректно путь к папке runs
    output_project = train_cfg.get("project", "runs")
    output_project = str(resolve_path(output_project, project_root).as_posix())

    # ✅ реализовала логику возобновления обучения модели
    resume = args.resume or args.resume_path is not None
    resume_path = None

    if resume:
        if args.resume_path:
            resume_path = resolve_path(args.resume_path, project_root)
            if not resume_path.exists():
                print(f"❌ Resume path not found: {resume_path}")
                sys.exit(1)
            print(f"🔄 Resuming from: {resume_path}")
        else:
            resume_path = find_last_checkpoint(project=output_project, experiment_name=run_name)
            if resume_path is None:
                print("❌ No checkpoint found. Run without --resume to start fresh.")
                sys.exit(1)
            print(f"🔄 Auto-resuming from: {resume_path}")

        model_name = resume_path.as_posix()
        print(f"📈 Continuing training | Total epochs: {epochs}")
    else:
        print(f"🚀 Starting YOLO11s training | Model: {model_name} | Epochs: {epochs}")

    # нормализовала пути для MLflow
    data_path_normalized = normalize_path(data_path)
    config_path_normalized = normalize_path(str(resolve_path(args.config, project_root)))

    # инициализировала MLflow 
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(cfg.get("mlflow", {}).get("experiment_name", "yolo11s-training"))

    print(f"📊 MLflow Tracking URI: {tracking_uri}")
    print(f"📁 Project root: {project_root}")
    print(f"📁 Output directory: {output_project}")
    print(f"📁 Data path: {data_path}")

    # настройка запуска MLflow
    mlflow_kwargs = {"run_name": run_name}
    if args.mlflow_run_id:
        mlflow_kwargs["run_id"] = args.mlflow_run_id

    with mlflow.start_run(**mlflow_kwargs):
        current_run_id = mlflow.active_run().info.run_id
        print(f"📝 MLflow Run ID: {current_run_id}")

        # логировала параметры
        params = {
            "model": model_name,
            "epochs": epochs,
            "batch": batch,
            "imgsz": imgsz,
            "data": data_path_normalized,
            "config_file": config_path_normalized,
            "resumed": resume,
            "output_project": output_project,
        }
        if resume_path:
            params["resume_path"] = normalize_path(str(resume_path))

        safe_params = {k: v for k, v in train_cfg.items()
                       if k not in params and k not in ["device", "workers", "patience", "save_period", "project", "name"]}
        params.update(safe_params)

        for key, value in params.items():
            try:
                mlflow.log_param(key, value)
            except Exception as e:
                if "Changing param values is not allowed" in str(e):
                    print(f"⚠️  Param '{key}' already logged, skipping")
                else:
                    raise

        # выключение встроенного MLflow в библиотеке Ультралитикс
        from ultralytics import settings
        settings.update({"mlflow": False})

        #  использовала  имя запуска run_name для YOLO  
        # # YOLO создаст структуру: {output_project}/{run_name}/weights/best.pt
       
        yolo_run_name = Path(run_name).name  
        # обучение с явно заданными переопределениями
        model = YOLO(model_name)

        train_kwargs = {
            "data": data_path,  
            "epochs": epochs,
            "batch": batch,
            "imgsz": imgsz,
            "project": output_project,  
            "name": yolo_run_name,  
            "exist_ok": True,
            "verbose": True,
            "device": train_cfg.get("device", "0"),
            "workers": train_cfg.get("workers", 0) if os.name == "nt" else 8,
            "patience": train_cfg.get("patience", 20),
            "save_period": train_cfg.get("save_period", 10),
        }

        if resume:
            train_kwargs["resume"] = True
            print(" режим возобновления обучения YOLO")

        print(f"🔧 YOLO train() kwargs:")
        print(f"   project: {train_kwargs['project']}")
        print(f"   name: {train_kwargs['name']}")
        print(f"   data: {train_kwargs['data']}")

        results = model.train(**train_kwargs)

        # сохранила итоговые метрики
        if hasattr(results, "results_dict"):
            for metric_name, value in results.results_dict.items():
                safe_name = metric_name.replace(" ", "_").replace("/", "_")
                mlflow.log_metric(safe_name, float(value))

        # сохранила артефакты модели, используя директорию results.save_dir из YOLOO
        if hasattr(results, "save_dir") and results.save_dir:
            save_dir = Path(results.save_dir).resolve()
        else:
            save_dir = Path(output_project) / yolo_run_name

        print(f"📁 YOLO save_dir: {save_dir}")

        best_weight = save_dir / "weights" / "best.pt"
        if best_weight.exists():
            mlflow.log_artifact(str(best_weight.as_posix()), artifact_path="model")
            print(f"✅ Logged best model: {best_weight}")
        else:
            print(f"⚠️  best.pt not found at: {best_weight}")
            # показывает фактически существующие элементы
            weights_dir = save_dir / "weights"
            if weights_dir.exists():
                print(f"📋 Contents of {weights_dir}:")
                for f in weights_dir.iterdir():
                    print(f"   - {f.name}")

        last_weight = save_dir / "weights" / "last.pt"
        if last_weight.exists():
            mlflow.log_artifact(str(last_weight.as_posix()), artifact_path="model/checkpoints")
            print(f"✅ Logged checkpoint: {last_weight}")

        print(f"🏁 Run complete: {current_run_id}")

        if not resume:
            print(f"\n💡 To resume this run later:")
            print(f"   python train.py --resume --run-name \"{run_name}\"")


if __name__ == "__main__":
    main()