"""Train one checkpoint the paper reports, with the hyperparameters ``config.yaml`` records for it.

``--run`` names an entry under ``runs:`` (``tier1``, ``tier2_efficientnet``, ``tier2_ark_plus``,
``A8``, ``A9``, ``A11``, ``A12``, ``A15``). The best epoch is written to
``outputs/models/<run_name>/best_model.pth`` with its ``training_history.json``, and copied to the
run's ``checkpoint`` path when it has one.

    python -m scripts.train --run tier1
    python -m scripts.train --run A15 --dry-run
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from tcrp.config import Settings, get_settings
from tcrp.training import TrainingConfig, train_model


def training_config(settings: Settings, run: str) -> TrainingConfig:
    """Merge the ``runs.<run>`` entry over the shared ``training`` defaults."""
    if run not in settings.runs:
        raise KeyError(f"unknown run {run!r}; config.yaml defines {sorted(settings.runs)}")
    spec, defaults = settings.runs[run], settings.training

    def pick(value: float | None, default: float) -> float:
        return default if value is None else value

    return TrainingConfig(
        backbone=spec.backbone,
        run_name=spec.run_name,
        batch_size=int(pick(spec.batch_size, defaults.batch_size)),
        lr_backbone=pick(spec.lr_backbone, defaults.lr_backbone),
        lr_head=pick(spec.lr_head, defaults.lr_head),
        epochs=int(pick(spec.epochs, defaults.epochs)),
        early_stopping_patience=int(pick(spec.early_stopping_patience, defaults.early_stopping_patience)),
        seed=defaults.seed,
        use_synthetic=spec.use_synthetic,
        use_classical_augmentation=spec.use_classical_augmentation,
        use_mixup_cutmix=spec.use_mixup_cutmix,
        num_workers=defaults.num_workers,
    )


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, choices=sorted(settings.runs))
    parser.add_argument("--dry-run", action="store_true", help="One epoch on a few batches, for a pipeline check.")
    args = parser.parse_args()

    result = train_model(training_config(settings, args.run), dry_run=args.dry_run, settings=settings)
    checkpoint = settings.runs[args.run].checkpoint
    if checkpoint:
        os.makedirs(os.path.dirname(checkpoint), exist_ok=True)
        shutil.copy2(result["model_weight_path"], checkpoint)
    print(f"[train] {args.run}: best_val_auc={result.get('best_val_auc')} -> {checkpoint or result['model_weight_path']}")


if __name__ == "__main__":
    main()
