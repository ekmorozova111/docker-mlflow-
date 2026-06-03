"""
Модель вывода в продакшен для YOLO11s

Регистрирует модель в реестре моделей MLflow (Model Registry) с тегом "PRD"

Запускает тестовое предсказание для проверки готовности к деплою
"""
import argparse
import os
import sys
import json
from pathlib import Path
from datetime import datetime

import mlflow
import mlflow.pytorch
from ultralytics import YOLO
import cv2
import numpy as np

import os
from dotenv import load_dotenv

# ✅ загрузила учетные данные из файла .env
load_dotenv()

import torch  
def _json_serializer(obj):
    """Fallback serializer for PyTorch/NumPy objects."""
    if isinstance(obj, torch.Tensor):
        return obj.cpu().tolist()
    if hasattr(obj, 'item'):  # обработала скаляры NumPy
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

# проверила что учетные данные загружены
if not os.getenv("AWS_ACCESS_KEY_ID"):
    print("⚠️  Warning: AWS/MinIO credentials not found. Check your .env file.")
else:
    print(f"✅ Credentials loaded | Endpoint: {os.getenv('MLFLOW_S3_ENDPOINT_URL')}")

def register_model_with_tag(
        model_path: str,
        model_name: str,
        run_id: str = None,
        stage: str = "Production",
        tags: dict = None
) -> str:
    """Register model in MLflow Registry with custom tags."""
    if tags is None:
        tags = {}
    tags["PRD"] = "true"
    tags["promoted_at"] = datetime.now().isoformat()
    tags["promoted_by"] = os.environ.get("USER", "unknown")

    # регистрация экспериментов из локального пути
    if run_id:
        model_uri = f"runs:/{run_id}/model"
    else:
        # сохранила локальную модель в MLflow
        with mlflow.start_run(nested=True):
            mlflow.pytorch.log_model(
                pytorch_model=YOLO(model_path).model,
                artifact_path="model",
                conda_env={"python": "3.11", "dependencies": ["ultralytics", "torch"]},
                registered_model_name=model_name
            )
            run_id = mlflow.active_run().info.run_id
        model_uri = f"runs:/{run_id}/model"

    # зарегистрировала и присвоила тег
    result = mlflow.register_model(model_uri, model_name)

    # добавила теги через клиент (MLflow не поддерживает добавление тегов напрямую в функции register_model)
    client = mlflow.tracking.MlflowClient()
    version = result.version

    # установила теги для модели
    for key, value in tags.items():
        client.set_model_version_tag(model_name, version, key, value)

    # перешла на следующий этап
    client.transition_model_version_stage(
        name=model_name,
        version=version,
        stage=stage
    )

    print(f"✅ Registered {model_name} v{version} with PRD tag")
    return version


def run_test_prediction(model_path: str, test_image: Path, confidence_threshold: float = 0.25) -> dict:
    """Запустила тестовое прогнозирование и верните структурированные результаты»."""
    model = YOLO(model_path)

    results = model.predict(
        source=str(test_image),
        conf=confidence_threshold,
        verbose=False,
        save=False,
        plots=False
    )

    if not results or not results[0].boxes:
        return {"image": str(test_image), "detections": 0, "predictions": [], "status": "no_detections"}

    predictions = []
    for box in results[0].boxes:
        # ✅ конвертировала значения тензоров в нативные типы 
        bbox = [float(x) for x in box.xyxy[0].tolist()]
        predictions.append({
            "class_id": int(box.cls[0]),
            "class_name": model.names[int(box.cls[0])],
            "confidence": float(box.conf[0]),
            "bbox": bbox,
            "center": [float((bbox[0] + bbox[2]) / 2), float((bbox[1] + bbox[3]) / 2)]
        })

    return {
        "image": str(test_image),
        "detections": len(predictions),
        "predictions": predictions,
        "status": "success"
    }


def main():
    parser = argparse.ArgumentParser(description="Promote YOLO11s model to Production")
    parser.add_argument("--model", type=str, required=True, help="Path to best.pt or MLflow run ID")
    parser.add_argument("--model-name", type=str, default="yolo11s-gun-detector", help="Registry model name")
    parser.add_argument("--test-image", type=str, required=True, help="Test image for validation")
    parser.add_argument("--run-id", type=str, default=None, help="MLflow run ID (if promoting from run)")
    parser.add_argument("--skip-registry", action="store_true", help="Only run test prediction, skip registration")
    args = parser.parse_args()

    # настройка MLflow
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)

    test_image = Path(args.test_image)
    if not test_image.exists():
        print(f"❌ Test image not found: {test_image}")
        sys.exit(1)

    print(f"🚀 Promoting model to Production")
    print(f"📦 Model: {args.model}")
    print(f"🖼️  Test image: {test_image}")

    # зарегистрировала модель 
    version = None
    if not args.skip_registry:
        version = register_model_with_tag(
            model_path=args.model,
            model_name=args.model_name,
            run_id=args.run_id,
            stage="Production",
            tags={"framework": "yolo11s", "task": "object_detection"}
        )

    # выполнила тестовый инференс
    print(f"\n🧪 Running test prediction...")
    prediction_result = run_test_prediction(args.model, test_image)

    # вывела результат
    print(f"\n📊 Test Prediction Results")
    print(f"  Image: {prediction_result['image']}")
    print(f"  Status: {prediction_result['status']}")
    print(f"  Detections: {prediction_result['detections']}")

    if prediction_result["predictions"]:
        print(f"\n  Top predictions:")
        for i, pred in enumerate(prediction_result["predictions"][:3], 1):
            print(f"    {i}. {pred['class_name']}: {pred['confidence']:.3f} @ {pred['bbox']}")

    # сохранила тестовый отчет
    report = {
        "timestamp": datetime.now().isoformat(),
        "model": args.model,
        "model_name": args.model_name,
        "version": version,
        "test_image": str(test_image),
        "prediction": prediction_result,
        "deployment_ready": prediction_result["status"] == "success" and prediction_result["detections"] > 0
    }

    report_path = Path("prod_promotion_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n💾 Promotion report saved to: {report_path.resolve()}")

    # финальный статус
    if report["deployment_ready"]:
        print(f"\n✅ Model {args.model_name} v{version} is READY for production deployment")
        print(f"🌐 Access via MLflow Registry: {tracking_uri}/#/models/{args.model_name}")
    else:
        print(f"\n⚠️  Model needs review before production deployment")
        sys.exit(1)

    return report


if __name__ == "__main__":
    main()