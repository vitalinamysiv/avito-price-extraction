# Avito Price Extraction

Решение задачи извлечения максимальной цены, которую покупатель готов заплатить за товар или услугу.

## Структура проекта

- candidate_extraction.py — извлечение денежных выражений.
- model_utils.py — подготовка признаков.
- train.py — обучение моделей.
- predict.py — получение предсказаний.
- evaluate.py — расчёт F1.
- artifacts/price_extractor.joblib — обученная модель.
- answer.csv — итоговые предсказания для Stepik.

## Установка

    pip install -r requirements.txt

## Данные

Поместите train.csv, val.csv и test.csv в папку data.
Исходные переписки в репозиторий не загружаются.

## Обучение

    python train.py --data-dir data --model-dir artifacts

## Предсказания

    python predict.py --input data/test.csv --model artifacts/price_extractor.joblib --output answer.csv

## Проверка качества

    python predict.py --input data/val.csv --model artifacts/price_extractor.joblib --output val_predictions.csv

    python evaluate.py --truth data/val.csv --pred val_predictions.csv

## Результаты

Macro-F1 на валидационной выборке: 0.7739.

Проверка точного присутствия предсказанных цен в сообщениях покупателей на val.csv: 0 нарушений.
