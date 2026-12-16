"""Последовательное обучение компонентов модели."""
import argparse
import subprocess
import sys
from pathlib import Path

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', default='data')
    p.add_argument('--model-dir', default='artifacts_retrained')
    a = p.parse_args()
    root = Path(__file__).resolve().parent
    out = Path(a.model_dir).resolve()
    data = Path(a.data_dir).resolve()
    for script, extra in [('train_base.py', []), ('train_context.py', ['--base-model', str(out/'price_extractor.joblib')]), ('train_ensemble.py', ['--base-model', str(out/'price_extractor.joblib'), '--context-model', str(out/'context_classifier.joblib')])]:
        subprocess.run([sys.executable, str(root/script), '--data-dir', str(data), '--model-dir', str(out), *extra], check=True)
if __name__ == '__main__':
    main()
