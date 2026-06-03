"""
Модуль тестирования работы для YOLO11s. Тестирует стабильность модели при незначительных возмущениях входных данных
"""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO


def perturb_image(
        image: np.ndarray,
        perturbation_type: str,
        intensity: float = 0.1
) -> np.ndarray:
    """применила легкое искажение к изображению."""
    img = image.copy().astype(np.float32)

    if perturbation_type == "noise":
        # добавила шум Гаусса
        noise = np.random.normal(0, intensity * 255, img.shape)
        img = np.clip(img + noise, 0, 255)

    elif perturbation_type == "brightness":
        # изменила яркость
        img = np.clip(img * (1 + intensity), 0, 255)

    elif perturbation_type == "contrast":
        # изменила контрастность
        mean = img.mean()
        img = np.clip((img - mean) * (1 + intensity) + mean, 0, 255)

    elif perturbation_type == "blur":
        # применила размытие по Гауссу
        kernel_size = int(5 * intensity) + 1
        if kernel_size % 2 == 0:
            kernel_size += 1
        img = cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)

    elif perturbation_type == "rotation":
        # небольшое вращение
        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, intensity * 10, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    return img.astype(np.uint8)


def test_robustness(
        model: YOLO,
        image_paths: list,
        perturbations: list = None,
        intensities: list = None
) -> dict:
    """проверила работу модели при внесении помех во входных данных."""
    if perturbations is None:
        perturbations = ["noise", "brightness", "contrast", "blur", "rotation"]
    if intensities is None:
        intensities = [0.05, 0.1, 0.2]

    results = {}

    for img_path in image_paths[:20]:  # выборка для оценки скорости
        original = cv2.imread(str(img_path))
        if original is None:
            continue

        # получила исходный инференс
        orig_results = model.predict(source=str(img_path), verbose=False, save=False)
        orig_boxes = len(orig_results[0].boxes) if orig_results else 0
        orig_confs = [float(b.conf[0]) for b in orig_results[0].boxes] if orig_results else []

        img_results = {
            "original": {
                "num_detections": orig_boxes,
                "avg_confidence": np.mean(orig_confs) if orig_confs else 0,
            },
            "perturbations": {}
        }

        for pert_type in perturbations:
            for intensity in intensities:
                perturbed = perturb_image(original, pert_type, intensity)

                # сохранила временный файл для YOLO 
                temp_path = Path("temp_robustness_test.jpg")
                cv2.imwrite(str(temp_path), perturbed)

                pert_results = model.predict(source=str(temp_path), verbose=False, save=False)
                pert_boxes = len(pert_results[0].boxes) if pert_results else 0
                pert_confs = [float(b.conf[0]) for b in pert_results[0].boxes] if pert_results else []

                key = f"{pert_type}_{intensity}"
                img_results["perturbations"][key] = {
                    "num_detections": pert_boxes,
                    "avg_confidence": np.mean(pert_confs) if pert_confs else 0,
                    "detection_delta": pert_boxes - orig_boxes,
                    "confidence_delta": (np.mean(pert_confs) if pert_confs else 0) - (
                        np.mean(orig_confs) if orig_confs else 0)
                }

                # очистка
                if temp_path.exists():
                    temp_path.unlink()

        results[str(img_path)] = img_results

    # сводная статистика
    summary = {
        "total_images": len(results),
        "avg_stability": [],
        "most_sensitive_perturbation": None,
    }

    # вычислила показатели стабильности
    for img_data in results.values():
        for pert_key, pert_data in img_data["perturbations"].items():
            stability = 1.0 - abs(pert_data["detection_delta"]) / max(img_data["original"]["num_detections"], 1)
            summary["avg_stability"].append(stability)

    if summary["avg_stability"]:
        summary["mean_stability"] = np.mean(summary["avg_stability"])
        summary["std_stability"] = np.std(summary["avg_stability"])

    return {"per_image": results, "summary": summary}


def main():
    parser = argparse.ArgumentParser(description="Robustness Testing for YOLO11s")
    parser.add_argument("--model", type=str, required=True, help="Path to model")
    parser.add_argument("--images", type=str, nargs="+", required=True, help="Test image paths")
    parser.add_argument("--output", type=str, default="robustness_report.json", help="Output file")
    args = parser.parse_args()

    print("🧪 Running robustness tests...")

    model = YOLO(args.model)
    image_paths = [Path(p) for p in args.images]

    report = test_robustness(model, image_paths)

    # сохранила отчет
    import json
    with open(args.output, "w") as f:
        json.dump(report, f, indent=2, default=str)

    # итоговый отчет
    summary = report["summary"]
    print(f"\n📊 Robustness Summary")
    print(f"  Images tested: {summary['total_images']}")
    if "mean_stability" in summary:
        print(f"  Mean stability score: {summary['mean_stability']:.3f} ± {summary['std_stability']:.3f}")
        print(
            f"  {'✅ Robust' if summary['mean_stability'] > 0.9 else '⚠️  Moderate' if summary['mean_stability'] > 0.7 else '❌ Sensitive'} to perturbations")

    print(f"\n💾 Report saved to: {Path(args.output).resolve()}")

    return report


if __name__ == "__main__":
    main()