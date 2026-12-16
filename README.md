# Avito Price Extraction — experimental v5

## What changed

The v5 predictor keeps the trained v2/v3/v4 model artifacts and the v4 ensemble logic for Goods, Transport and Realty. For Services it adds a rule-based intent/reranking layer for budget phrases, quoted offers, rejected prices and non-price quantities. It also excludes time-like values and duration mentions.

**Important:** Services rules and thresholds were selected using the supplied `val.csv`. The reported validation score is therefore a tuned development score, not an independent estimate of Stepik hidden-test performance. Keep the v4 baseline as a fallback.

## Files

- `v2/` — v2 model, vectorizers and code.
- `v3/` — v3 model, vectorizers and code.
- `v4/` — v4 model, inference/evaluation code, plus `predict_v5.py`.
- `answer.csv` — v5 predictions for the supplied `test.csv`, Stepik format.
- `answer_v5.csv` — same v5 test predictions, versioned copy.
- `report_v5.md` — validation results and limitations.

## Install and run

Use Python 3.12 and install dependencies:

```bash
pip install -r v4/requirements.txt
```

Place `train.csv`, `val.csv` and `test.csv` in `data/`. To reproduce v5 predictions:

```bash
python v4/predict_v5.py --input data/test.csv --model-v2 v2/artifacts_v2/price_extractor_v2.joblib --model-v3 v3/artifacts_v3/price_extractor_v3.joblib --model-v4 v4/artifacts_v4/price_extractor_v4.joblib --output answer.csv
```

To check the local validation result:

```bash
python v4/predict_v5.py --input data/val.csv --model-v2 v2/artifacts_v2/price_extractor_v2.joblib --model-v3 v3/artifacts_v3/price_extractor_v3.joblib --model-v4 v4/artifacts_v4/price_extractor_v4.joblib --output val_predictions_v5.csv --validation
```

## Upload to GitHub

Unzip this package and upload/commit the **contents** of the extracted folder to the repository root, preserving the `v2`, `v3` and `v4` directories. Do not upload the ZIP as a nested file. If you want to keep the stable submission unchanged, keep a copy of the current repository or create a `v5` branch before replacing files.
