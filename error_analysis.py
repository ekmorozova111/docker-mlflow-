"""
Модуль анализа ошибок для YOLO11s с автоматическим обнаружением моделей

Определяет категории ошибок

Сравнивает текущую модель с базовой моделью 

Генерирует практические инсайты (рекомендации к действию)

Автоматически находит чекпоинты моделей с помощью указания 8флага

Автоматически находит конкретно файл baseline.pt с помощью флага --auto-baseline
"""
import argparse
import json
import os
import logging
import sys
from pathlib import Path
from collections import defaultdict
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO


def _numpy_to_native(obj):
    """конвертирую типы numpy/pandas в нативные типы Python для сериализации в JSON."""
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if hasattr(obj, "item"):
        return obj.item()
    raise TypeError(f"Объект, типа {type(obj).__name__} не может быть сериализован в JSON")


# Configure logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def find_model_checkpoints(
        search_dirs: list[str] = None,
        model_type: str = "best",  # "best", "last", or "baseline"
        min_size_mb: float = 1.0
) -> list[tuple[Path, float]]:
    """
    Автоматический поиск чекпоинтов моделей YOLO в стандартных директориях вывода.

Аргументы:

search_dirs: Директории для поиска.

model_type: "best" (лучшая), "last" (последняя) или "baseline" (базовая) (ищет файл baseline.pt).

min_size_mb: Минимальный размер файла в Мегабайтах.

Возвращает:

Список кортежей вида (путь_к_чекпоинту, временная_метка_изменения), отсортированный по новизне (от самых свежих к старым).
    """
    if search_dirs is None:
        search_dirs = [
            "runs/mlops", "runs/train", "runs/detect", "runs/segment",
            "runs", "models", "checkpoints", "baseline", "."
        ]

    candidates = []

    # ✅ Специальная обработка для baseline.pt — сначала искать по точному совпадению имени
    if model_type == "baseline":
        filename = "baseline.pt"
        for search_dir in search_dirs:
            search_path = Path(search_dir)
            if not search_path.exists():
                continue
            # нашла точное совпадение [файла] baseline.pt в поддиректориях weights 
            for pt_file in list(search_path.rglob(f"weights/{filename}")) + list(search_path.rglob(filename)):
                if pt_file.exists() and pt_file.stat().st_size >= min_size_mb * 1024 * 1024:
                    mtime = pt_file.stat().st_mtime
                    candidates.append((pt_file, mtime))
                    logger.debug(f"  Found baseline: {pt_file} ({pt_file.stat().st_size / 1024 ** 2:.1f}MB)")
    else:
        # стандартный поиск файлов/ last.pt search
        filename = f"{model_type}.pt"
        for search_dir in search_dirs:
            search_path = Path(search_dir)
            if not search_path.exists():
                continue
            for pt_file in search_path.rglob(f"weights/{filename}"):
                if pt_file.exists() and pt_file.stat().st_size >= min_size_mb * 1024 * 1024:
                    mtime = pt_file.stat().st_mtime
                    candidates.append((pt_file, mtime))
                    logger.debug(f"  Found: {pt_file} ({pt_file.stat().st_size / 1024 ** 2:.1f}MB)")

    candidates.sort(key=lambda x: x[1], reverse=True)
    return candidates


def find_baseline_model(search_dirs: list[str] = None) -> Path | None:
    """
    Целенаправленный поиск [файла] baseline.pt с переключением  на best.pt в случае его отсутствия.

    Возвращает:

    Путь к базовой модели (baseline), если она найдена; в противном случае — None
    """
    # Сначала нашла явный baseline.pt
    baseline_candidates = find_model_checkpoints(search_dirs, model_type="baseline")
    if baseline_candidates:
        logger.info(f"✅ Found explicit baseline.pt: {baseline_candidates[0][0]}")
        return baseline_candidates[0][0]

    # Резервный вариант: использовать самый best.pt в качестве потенциальной модели для продакшн
    logger.info("⚠️  baseline.pt not found, falling back to most recent best.pt")
    best_candidates = find_model_checkpoints(search_dirs, model_type="best")
    if best_candidates:
        logger.info(f"✅ Using best.pt as baseline: {best_candidates[0][0]}")
        return best_candidates[0][0]

    return None


def resolve_yolo_split_path(data_yaml: Path, split: str = "test") -> Path:
    """Определила пути к датасету YOLO точно так же, как это делает Ultralytics."""
    import yaml
    with open(data_yaml, 'r') as f:
        cfg = yaml.safe_load(f)

    yaml_dir = data_yaml.parent.resolve()
    base_rel = cfg.get('path', '.')
    base_path = Path(base_rel).resolve() if Path(base_rel).is_absolute() else (yaml_dir / base_rel).resolve()

    split_rel = cfg.get(split)
    if not split_rel:
        raise ValueError(f"Split '{split}' not defined in {data_yaml}")

    if isinstance(split_rel, list):
        split_rel = split_rel[0]

    resolved = (base_path / split_rel).resolve()

    if not resolved.exists():
        logger.debug(f"📍 Path Resolution Debug:")
        logger.debug(f"   YAML: {data_yaml.resolve()}, path: {cfg.get('path')}, base: {base_path}")
        logger.debug(f"   {split}: {split_rel} → {resolved} (exists: {resolved.exists()})")

        # поиск других вариантов
        for fallback in [yaml_dir / f"{split}/images", yaml_dir.parent / split / "images"]:
            if fallback.exists():
                logger.warning(f"⚠️  Using fallback path: {fallback}")
                return fallback

    return resolved


def analyze_predictions(model, data_yaml, split="test", confidence_threshold=0.25, max_images=50):
    split_dir = resolve_yolo_split_path(data_yaml, split)
    if not split_dir.exists():
        raise ValueError(f"Split directory not found: {split_dir}")

    image_paths = list(split_dir.glob("*.jpg")) + list(split_dir.glob("*.png"))
    if not image_paths:
        image_paths = list(split_dir.rglob("*.jpg")) + list(split_dir.rglob("*.png"))
    if not image_paths:
        raise ValueError(f"No images found in {split_dir}")

    logger.info(f"📊 Analyzing {min(len(image_paths), max_images)}/{len(image_paths)} images from {split}")

    errors = defaultdict(list)

    for img_path in image_paths[:max_images]:
        try:
            results = model.predict(source=str(img_path), conf=confidence_threshold, verbose=False, save=False,
                                    plots=False)
            if not results or not results[0].boxes:
                errors["false_negative"].append(str(img_path))
                continue
            for box in results[0].boxes:
                cls_id, conf = int(box.cls[0]), float(box.conf[0])
                if conf < 0.5:
                    errors["low_confidence"].append({
                        "image": str(img_path), "class": model.names.get(cls_id, f"class_{cls_id}"),
                        "confidence": conf, "bbox": [float(x) for x in box.xyxy[0].tolist()]
                    })
        except Exception as e:
            logger.warning(f"⚠️  Error on {img_path}: {e}")
            errors["processing_error"].append(str(img_path))

    return {
        "total_images": len(image_paths), "analyzed": min(len(image_paths), max_images),
        "error_summary": {k: len(v) for k, v in errors.items()},
        "samples": {k: v[:5] for k, v in errors.items()}, "split_directory": str(split_dir)
    }


def compare_with_baseline(candidate_metrics: dict, baseline_metrics: dict, metric_names: list = None) -> pd.DataFrame:
    if metric_names is None:
        metric_names = ["mAP50", "mAP50-95", "precision", "recall"]
    comparisons = []
    for metric in metric_names:
        cand_val, base_val = candidate_metrics.get(metric, 0), baseline_metrics.get(metric, 0)
        diff = cand_val - base_val
        comparisons.append({
            "metric": metric, "baseline": base_val, "candidate": cand_val,
            "delta": diff, "pct_change": (diff / base_val * 100) if base_val != 0 else 0, "improved": diff > 0
        })
    return pd.DataFrame(comparisons)


def format_model_choice(candidates: list[tuple[Path, float]], label: str) -> str:
    if not candidates:
        return f"❌ No {label} found"
    lines = [f"📦 Found {len(candidates)} {label}:"]
    for i, (path, mtime) in enumerate(candidates[:5], 1):
        size_mb = path.stat().st_size / (1024 * 1024)
        modified = datetime.fromtimestamp(mtime).strftime('%Y-%m-%d %H:%M')
        rel_path = path.relative_to(Path.cwd()) if path.is_relative_to(Path.cwd()) else path
        lines.append(f"  {i}. {rel_path} ({size_mb:.1f}MB, {modified})")
    if len(candidates) > 5:
        lines.append(f"  ... and {len(candidates) - 5} more")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Error Analysis for YOLO11s with Auto-Model Discovery")

    # запустила аргументы модели
    model_group = parser.add_mutually_exclusive_group(required=True)
    model_group.add_argument("--model", "--candidate", type=str, help="Path to candidate model")
    model_group.add_argument("--auto", action="store_true", help="Auto-find candidate AND baseline")
    model_group.add_argument("--auto-candidate", action="store_true", help="Auto-find candidate only")

    # запустила обновленные аргументы базовой модели (baseline) с поддержкой файла baseline.pt
    baseline_group = parser.add_mutually_exclusive_group()
    baseline_group.add_argument("--baseline", type=str, help="Explicit path to baseline model (baseline.pt or best.pt)")
    baseline_group.add_argument("--auto-baseline", action="store_true",
                                help="Auto-find baseline.pt (fallback: best.pt)")

    # общие аргументы
    parser.add_argument("--data", type=str, required=True, help="Dataset YAML")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--output", type=str, default="error_analysis.json")
    parser.add_argument("--max-images", type=int, default=50)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--list-models", action="store_true", help="List available models and exit")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")

    args = parser.parse_args()

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    project_root = Path(__file__).parent.resolve()

    # 🔍 сделала автоматический поиск модели-кандидата
    if args.auto or args.auto_candidate:
        logger.info("🔎 Auto-searching for candidate model (best.pt)...")
        candidates = find_model_checkpoints(model_type="best")

        if args.list_models:
            print("\n" + "=" * 70 + "\n📦 AVAILABLE CANDIDATE MODELS\n" + "=" * 70)
            print(format_model_choice(candidates, "candidate models"))
            print("=" * 70 + "\n")
            if not args.auto:
                sys.exit(0)

        if not candidates:
            logger.error("❌ No candidate model found. Train first or use --model <path>")
            sys.exit(1)
        candidate_path = candidates[0][0]
        logger.info(f"✅ Selected candidate: {candidate_path}")
    else:
        candidate_path = Path(args.model)
        if not candidate_path.is_absolute():
            candidate_path = (project_root / candidate_path).resolve()
        if not candidate_path.exists():
            logger.error(f"❌ Candidate not found: {candidate_path}")
            sys.exit(1)
        logger.info(f"📍 Using candidate: {candidate_path}")

    # 🔍 Автоматический поиск baseline модели (с приоритетом для файла baseline.pt)
    if args.auto or args.auto_baseline:
        logger.info("🔎 Auto-searching for baseline model (baseline.pt → best.pt)...")
        baseline_path = find_baseline_model()

        if baseline_path is None:
            logger.error("❌ No baseline model found. Train a baseline or use --baseline <path>")
            sys.exit(1)
        logger.info(f"✅ Selected baseline: {baseline_path.name}")

    elif args.baseline:
        baseline_path = Path(args.baseline)
        if not baseline_path.is_absolute():
            baseline_path = (project_root / baseline_path).resolve()
        if not baseline_path.exists():
            logger.error(f"❌ Baseline not found: {baseline_path}")
            sys.exit(1)
        logger.info(f"📍 Using baseline: {baseline_path}")
    else:
        logger.error("❌ Specify baseline: --baseline <path> or --auto-baseline")
        sys.exit(1)

    # определила путь к данным
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = (project_root / data_path).resolve()
    if not data_path.exists():
        logger.error(f"❌ Data YAML not found: {data_path}")
        sys.exit(1)

    logger.info(f"\n🔍 Error Analysis Setup")
    logger.info(f"   Candidate: {candidate_path.name}")
    logger.info(f"   Baseline:  {baseline_path.name}")
    logger.info(f"   Dataset:   {data_path.name} | Split: {args.split}")

    # загрузила модели
    logger.info("🔄 Loading models...")
    try:
        candidate = YOLO(str(candidate_path))
        baseline = YOLO(str(baseline_path))
    except Exception as e:
        logger.error(f"❌ Failed to load model: {e}")
        sys.exit(1)

    # анализ
    logger.info(f"\n📊 Analyzing candidate model...")
    candidate_errors = analyze_predictions(candidate, data_path, args.split, args.conf, args.max_images)

    logger.info(f"📊 Analyzing baseline model...")
    baseline_errors = analyze_predictions(baseline, data_path, args.split, args.conf, args.max_images)

    # Временные метрики (в продакшене заменить на значения, загруженные из MLflow)
    candidate_metrics = {"mAP50": 0.82, "precision": 0.79, "recall": 0.75}
    baseline_metrics = {"mAP50": 0.78, "precision": 0.76, "recall": 0.72}

    comparison_df = compare_with_baseline(candidate_metrics, baseline_metrics)

    # сделала отчет (исправила проблему циклической ссылкe)
    error_comparison = {
        k: {
            "candidate": candidate_errors["error_summary"].get(k, 0),
            "baseline": baseline_errors["error_summary"].get(k, 0),
            "delta": candidate_errors["error_summary"].get(k, 0) - baseline_errors["error_summary"].get(k, 0)
        }
        for k in set(candidate_errors["error_summary"]) | set(baseline_errors["error_summary"])
    }

    report = {
        "candidate_model": str(candidate_path),
        "baseline_model": str(baseline_path),
        "dataset": str(data_path),
        "split": args.split,
        "candidate_analysis": candidate_errors,
        "baseline_analysis": baseline_errors,
        "error_comparison": error_comparison,
        "metric_comparison": comparison_df.to_dict(orient="records"),
        "summary": {
            "overall_improvement": comparison_df["improved"].mean() > 0.5,
            "key_gains": comparison_df[comparison_df["pct_change"] > 5]["metric"].tolist(),
            "areas_for_improvement": comparison_df[comparison_df["pct_change"] < -5]["metric"].tolist(),
            "error_reduction": any(val["delta"] < 0 for val in error_comparison.values())
        }
    }

    # сохранила отчет
    output_path = Path(args.output)
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2, default=_numpy_to_native)

    # вывод текста
    logger.info(f"\n📋 Error Analysis Summary")
    logger.info(f"   Images: {candidate_errors['analyzed']}/{candidate_errors['total_images']}")
    logger.info(f"   Split dir: {candidate_errors['split_directory']}")

    if candidate_errors["error_summary"]:
        logger.info(f"   Error categories:")
        for cat, count in candidate_errors["error_summary"].items():
            base_count = baseline_errors["error_summary"].get(cat, 0)
            delta = count - base_count
            symbol = "📉" if delta < 0 else "📈" if delta > 0 else "➡️"
            logger.info(f"     {symbol} {cat}: {count} (baseline: {base_count}, Δ: {delta:+d})")

    logger.info(f"\n📈 Metric Comparison")
    logger.info(f"\n{comparison_df.to_string(index=False)}")
    logger.info(f"\n💾 Report: {output_path.resolve()}")

    return report


if __name__ == "__main__":
    main()