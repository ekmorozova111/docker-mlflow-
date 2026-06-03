"""Скрипт валидации модели YOLO11s с автообнаружением и диагностикой путей."""
import argparse
import os
import sys
import logging
from pathlib import Path
from datetime import datetime

from ultralytics import YOLO

# настроила логирование
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)


def resolve_path(path_str: str, base_dir: Path = None) -> Path:
    """Преобразовала путь в абсолютный с корректной обработкой Windows/Linux."""
    if not path_str:
        return Path()
    p = Path(path_str)
    if p.is_absolute():
        return p.resolve()
    base = base_dir or Path.cwd()
    return (base / p).resolve()


def find_best_model(search_dirs: list[str] = None) -> Path | None:
    """
     поиск файла best.pt в стандартных директориях вывода YOLO.

    Возвращает:
     Путь к файлу best.pt, если он найден, в противном случае — None
    """
    if search_dirs is None:
        search_dirs = [
            "runs/detect",
            "runs/train",
            "runs/segment",
            "runs",
            "."
        ]

    candidates = []
    for search_dir in search_dirs:
        search_path = Path(search_dir)
        if not search_path.exists():
            continue

        # нашла все файлы best.pt
        for best_pt in search_path.rglob("weights/best.pt"):
            if best_pt.exists():
                mtime = best_pt.stat().st_mtime
                candidates.append((mtime, best_pt))
                logger.debug(f"  Found: {best_pt} (modified: {datetime.fromtimestamp(mtime)})")

    if not candidates:
        return None

    # Вернула последние изменения
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def diagnose_model_path(model_arg: str, project_root: Path) -> dict:
    """
    Диагностировала причину, по которой путь к модели не загружается.
    """
    result = {
        "original": model_arg,
        "resolved": None,
        "exists": False,
        "error": None,
        "suggestions": []
    }

    # преобразовала путь
    try:
        resolved = resolve_path(model_arg, project_root)
        result["resolved"] = str(resolved)

        # проверка наличия
        if resolved.exists():
            result["exists"] = True
            result["size_mb"] = resolved.stat().st_size / (1024 * 1024)
        else:
            result["error"] = "File not found"

            # проверила распространенные ошибки
            if "\\" in model_arg and "/" in model_arg:
                result["suggestions"].append("Mixed path separators - use only forward slashes or backslashes")

            # проверила существует ли родительская директория
            if not resolved.parent.exists():
                result["suggestions"].append(f"Parent directory doesn't exist: {resolved.parent}")

            # проверила наличие вложенного паттерна runs
            if "runs" in resolved.parts and resolved.parts.count("runs") > 1:
                result["suggestions"].append("Detected nested 'runs/' directories - try simplifying the path")

            # сообщение предлагает автоматический поиск
            result["suggestions"].append("Use --auto to let the script find your model automatically")

    except Exception as e:
        result["error"] = str(e)

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Validate YOLO11s model with auto-discovery and diagnostics"
    )
    parser.add_argument("--model", type=str, default=None, help="Path to best.pt (optional if --auto)")
    parser.add_argument("--auto", action="store_true", help="Auto-find most recent best.pt")
    parser.add_argument("--data", type=str, required=True, help="Path to dataset YAML")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--imgsz", type=int, default=640, help="Image size for validation")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="IoU threshold for NMS")
    parser.add_argument("--diagnose", action="store_true", help="Only diagnose path, don't run validation")
    args = parser.parse_args()

    project_root = Path(__file__).parent.resolve()
    logger.info(f"📁 Project root: {project_root}")

    # 🔍 обработка пути к модели
    if args.auto:
        logger.info("🔎 Auto-searching for best.pt...")
        model_path = find_best_model()
        if model_path is None:
            logger.error("❌ No best.pt found in common directories")
            logger.info("💡 Try specifying --model explicitly or check your training output")
            sys.exit(1)
        logger.info(f"✅ Found: {model_path}")
    elif args.model:
        model_path = resolve_path(args.model, project_root)
        logger.info(f"📍 Using model: {model_path}")
    else:
        logger.error("❌ Specify --model <path> or use --auto to find model automatically")
        sys.exit(1)

    # 🔬 диагностический режим для проверки путей к модели
    if args.diagnose:
        logger.info("🔍 Running path diagnostics...")
        diag = diagnose_model_path(args.model or str(model_path), project_root)

        print("\n" + "=" * 60)
        print("📋 PATH DIAGNOSTIC REPORT")
        print("=" * 60)
        print(f"Original path:  {diag['original']}")
        print(f"Resolved path:  {diag['resolved']}")
        print(f"Exists:         {'✅ Yes' if diag['exists'] else '❌ No'}")
        if diag.get("size_mb"):
            print(f"File size:      {diag['size_mb']:.2f} MB")
        if diag["error"]:
            print(f"Error:          {diag['error']}")
        if diag["suggestions"]:
            print("\n💡 Suggestions:")
            for i, sug in enumerate(diag["suggestions"], 1):
                print(f"  {i}. {sug}")
        print("=" * 60 + "\n")

        if not diag["exists"]:
            # список файлов которые расположены рядом
            parent = model_path.parent if model_path else project_root
            if parent.exists():
                logger.info(f"📁 Contents of {parent}:")
                for item in parent.iterdir():
                    marker = "🎯" if "best.pt" in item.name or "last.pt" in item.name else "  "
                    logger.info(f"  {marker} {item.name}")
            sys.exit(1)
        else:
            logger.info("✅ С путем всё в порядке. Делаю запуск.")
            sys.exit(0)

    # ✅ запуск проверки
    if not model_path.exists():
        logger.error(f"❌ Model file not found: {model_path}")
        diag = diagnose_model_path(str(model_path), project_root)
        if diag["suggestions"]:
            logger.info("💡 Try these fixes:")
            for sug in diag["suggestions"]:
                logger.info(f"   • {sug}")
        sys.exit(1)

    # преобразовала путь к данным
    data_path = resolve_path(args.data, project_root)
    if not data_path.exists():
        logger.error(f"❌ Data YAML not found: {data_path}")
        sys.exit(1)

    logger.info(f"🔍 Validating model: {model_path.name}")
    logger.info(f"📊 Dataset: {data_path.name}")
    logger.info(f"📐 Split: {args.split} | ImgSize: {args.imgsz}")

    # загрузила модель с обработкой ошибок
    try:
        logger.info("🔄 Loading model weights...")
        model = YOLO(str(model_path))
        logger.info("✅ Model loaded successfully")
    except FileNotFoundError as e:
        logger.error(f"❌ Failed to load model: {e}")
        logger.error("💡 This usually means the file path is incorrect or the file is corrupted")
        logger.info("💡 Try: python validate.py --auto --diagnose")
        sys.exit(1)
    except Exception as e:
        logger.error(f"❌ Unexpected error loading model: {type(e).__name__}: {e}")
        sys.exit(1)

    # выполнила проверку
    try:
        logger.info(f"\n🚀 Starting validation on '{args.split}' split...")
        results = model.val(
            data=str(data_path),
            split=args.split,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            verbose=True,
            plots=True,
            save_json=True,
            project="runs/validation",
            name=f"{args.split}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            exist_ok=True
        )

        # вывела ключевые метрики
        logger.info("\n📊 Validation Results:")
        metrics = results.results_dict
        for key in ["metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"]:
            if key in metrics:
                clean_key = key.split("/")[-1].replace("(B)", "").strip()
                logger.info(f"  {clean_key}: {metrics[key]:.4f}")

        # показывает где были сохранены результаты
        save_dir = Path(results.save_dir).resolve()
        logger.info(f"\n💾 Results saved to: {save_dir}")
        logger.info(f"📈 View plots in: {save_dir}")

        # показывает информацию о MLflow
        logger.info("\n💡 Tip: To track this run in MLflow later:")
        logger.info(f"   Set MLFLOW_TRACKING_URI=http://localhost:5000")
        logger.info(f"   Then re-run with: python validate.py --model \"{model_path}\" --data \"{data_path}\"")

    except Exception as e:
        logger.error(f"❌ Validation failed: {type(e).__name__}: {e}")
        import traceback
        logger.debug("Full traceback:", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()