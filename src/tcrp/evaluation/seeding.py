"""Seed the stochastic Stage 2 inference so a rerun reproduces its probabilities exactly.

MC Dropout masks and the torchvision TTA views (``RandomHorizontalFlip``, ``RandomAffine``)
both draw from torch's global generators, so one :func:`torch.manual_seed` per evaluation
fixes them. The cascade evaluates images one at a time in a fixed CSV order and Tier 1 is
deterministic, so the sequence of Tier 2 draws is fixed too: no per-image generator is needed.
"""

from __future__ import annotations

import argparse
import random

import numpy as np
import torch


def seed_everything(seed: int) -> int:
    """Seed python ``random``, numpy and torch (CPU and every CUDA device); return ``seed``.

    Also pins cuDNN to deterministic kernels, so a GPU rerun on the same hardware and software
    stack repeats bit for bit. Different GPUs or library versions may still differ in the last
    floating-point digits.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return seed


def add_seed_argument(parser: argparse.ArgumentParser, default: int) -> None:
    """Add ``--seed`` to an evaluator CLI, defaulting to ``evaluation.seed`` from config."""
    parser.add_argument(
        "--seed",
        type=int,
        default=default,
        help=f"Seed for MC Dropout masks and TTA views (default: evaluation.seed = {default})",
    )
