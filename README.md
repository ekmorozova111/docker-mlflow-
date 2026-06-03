# YOLO11s обучение с интеграцией MLflow

Полный (сквозной) пайплайн обучения модели детекции объектов YOLO11s с трекингом экспериментов в MLflow, хранилищем артефактов MinIO и бэкендом на PostgreSQL.

## Набор команд

### 1. Запуск инфраструктуры
```bash
# сначала нужно активировать виртуальное окружение 
.\.venv\Scripts\activate 
# теперь нужно поднять докер
docker compose up -d


набор команд для запуска Pipeline
1. Train & Log Experiment
# Полный цикл MLOps-обучения с использованием MLflow
python mlops_pipeline.py `
  --config config.yaml `
  --data data/gun_dataset2/data.yaml `
  --seed 42 `
  --run-name "gun-detector-v1"
  
2. Валидация после обучения модели запускается с командой 
python validation.py `
  --auto  `
  --data "C:\Users\Morozov's family\PycharmProjects\docker-mlflow\docker-mlflow\data\gun_dataset2\data.yaml" `
  --split test `
  --imgsz 640

3. Запустила анализ ошибок и сравнила с базовой моделью 
python error_analysis.py `
  --model "runs/mlops/gun-detector-v1/weights/best.pt" `
  --baseline "baseline/baseline.pt" `
  --data data/gun_dataset2/data.yaml `
  --output error_report_v1.json

3. Проверка устойчивости
# проверка на тестовых изобрражениях
python robustness_test.py `
  --model "runs/mlops/gun-detector-v2/weights/best.pt" `
  --images data/gun_dataset2/test/images/001.jpg data/gun_dataset2/test/images/002.jpg `
  --output robustness_v2.json

4. переела в Production
# Перевести на следующий этап с проверкой на тестовом инференсе
python promote_to_prod.py `
  --model "runs/mlops/gun-detector-v1/weights/best.pt" `
  --model-name "yolo11s-gun-detector" `
  --test-image "data/gun_dataset2/test/images/78_jpeg.rf.353cf44980b83a2bf5893c1843e7d5a9.jpg" `
  --run-id "abc123..."  # указание id эксперимента в MLflow

5. Возобновление прерванного обучения из последнего чекпойнта
python mlops_pipeline.py `
  --config config.yaml `
  --data data/gun_dataset2/data.yaml `
  --resume `
  --seed 42

