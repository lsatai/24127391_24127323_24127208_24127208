"""YAML/CSV experiment launcher connected to the MNIST trainer."""
import argparse
import csv
from pathlib import Path
import sys
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from dropout_lab.train import fit, fingerprint, set_all_seeds


def compute_fingerprint(config_text):
    config = yaml.safe_load(config_text)
    config.setdefault('phase', 'tune')
    return fingerprint(config)


class CSVLogger:
    def __init__(self, path, fieldnames):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._file = open(path, 'w', encoding='utf-8', newline='')
        self.writer = csv.DictWriter(self._file, fieldnames=fieldnames, extrasaction='ignore')
        self.writer.writeheader()

    def log(self, row):
        self.writer.writerow(row)
        self._file.flush()

    def close(self):
        self._file.close()


def train(config, logger):
    return fit(config, PROJECT_ROOT, logger=logger)['results']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--force', action='store_true', help='Discard old checkpoint and retrain')
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    parser.add_argument('--output-root', type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    config.setdefault('phase', 'tune')
    if args.device:
        config['device'] = args.device
    run_id = fingerprint(config)
    logger = CSVLogger(args.output_root / 'logs' / f'{run_id}.csv',
                       ['epoch', 'train_loss', 'train_acc', 'val_loss', 'val_acc',
                        'learning_rate', 'momentum', 'seconds'])
    try:
        fit(config, args.output_root, run_id, logger, args.force)
        print(f"[DONE] {args.output_root / 'results' / (run_id + '.json')}")
    finally:
        logger.close()


if __name__ == '__main__':
    main()
