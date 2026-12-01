import argparse
import dataclasses
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

# Add src/ and the project root to path, so this runs both by path and as `python -m scripts...`.
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, 'src'))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from tcrp.config import get_settings
from tcrp.data.augmentation import ClassicalAugmentation
from tcrp.data.datasets import NIHChestXrayDataset, smoke_subset
from tcrp.evaluation.metrics import (
    brier_score,
    calibration_slope_intercept,
    classwise_ece,
    compute_all_metrics,
    expected_calibration_error,
    negative_log_likelihood,
)
from tcrp.evaluation.provenance import result_source, write_source_sidecar
from tcrp.evaluation.seeding import add_seed_argument, seed_everything
from tcrp.models import ModelFactory
from tcrp.uncertainty.calibration import calibrate_temperature
from tcrp.uncertainty.conformal import ConformalPredictor

from scripts.evaluate_ablation import (
    EvalConfig,
    assert_finite_probs,
    predict_probs_plain,
    predict_probs_uncertain_decomposed_at,
    routing_decisions,
)


def setup_mlflow_local(
    experiment_name: str = "chest_xray_tiered", tracking_uri: str = "experiments/mlruns"
) -> bool:
    """Configure a local MLflow tracking store (best-effort).

    Newer MLflow versions reject the filesystem tracking backend unless
    ``MLFLOW_ALLOW_FILE_STORE`` is set, so we opt in explicitly. Any failure is
    non-fatal: the evaluation still writes its result JSON without MLflow.

    Returns:
        True if MLflow tracking was initialized, False otherwise.
    """
    try:
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        os.makedirs(tracking_uri, exist_ok=True)
        absolute_uri = f"file://{os.path.abspath(tracking_uri)}"
        mlflow.set_tracking_uri(absolute_uri)
        mlflow.set_experiment(experiment_name)
        print(f"MLflow initialized. Tracking URI: {absolute_uri}, Experiment: {experiment_name}")
        return True
    except Exception as exc:
        print(f"Warning: MLflow tracking unavailable ({exc}); continuing without MLflow logging.")
        return False

def str2bool(v: str) -> bool:
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def load_model_weights(model: torch.nn.Module, weights_path: str, device: torch.device) -> None:
    """Load weights into a model, unwrapping a training checkpoint if needed.

    Training saves checkpoints as {'epoch', 'best_metric', 'model_state_dict', ...},
    but load_state_dict expects the bare state dict. Passing the whole wrapper raised
    'Missing/Unexpected key(s)' RuntimeError and made A13/A14 fail within seconds.
    """
    checkpoint = torch.load(weights_path, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        checkpoint = checkpoint['model_state_dict']
    model.load_state_dict(checkpoint)

# TieredSystem's deferral rule: flag an escalated case whose predicted-class variance exceeds this
# value or whose conformal set holds both classes.
DEFERRAL_VARIANCE = 0.1
CLASSES = ("No Finding", "Pneumothorax")


def run_cascade(
    tier1: torch.nn.Module,
    tier2: torch.nn.Module,
    dataset: Any,
    *,
    tau0: float,
    window: int,
    delta: float,
    mc_passes: int,
    tta_passes: int,
    temperature: float,
    cp: ConformalPredictor | None,
    cfg: EvalConfig,
    device: torch.device,
) -> pd.DataFrame:
    """Run the A13 cascade over ``dataset`` in batches; return one row per image, in file order.

    Same decisions as ``TieredSystem.route`` image by image: routing depends only on the Tier 1
    confidences in file order, so Tier 1 runs on whole batches (fp32, so AMP cannot flip a
    borderline routing decision) and the dynamic threshold is replayed over them afterwards.
    Escalated images then go through micro-batched MC Dropout x TTA, which yields the raw and the
    temperature-scaled Tier 2 probabilities from the same forwards.
    """
    t1_loader = DataLoader(
        dataset, batch_size=max(cfg.batch_size, 64), shuffle=False, num_workers=cfg.num_workers
    )
    image_ids: list[str] = []
    y_true: list[int] = []
    tier1_prob: list[float] = []
    tier1_conf: list[float] = []
    tier1_cfg = dataclasses.replace(cfg, amp=False)
    for images, labels, ids in tqdm(t1_loader, desc="A13 tier1"):
        probs = predict_probs_plain(tier1, images, tier1_cfg, device)
        tier1_prob.extend(probs[:, 1].tolist())
        tier1_conf.extend(probs.max(dim=1).values.tolist())
        y_true.extend(int(v) for v in labels.tolist())
        image_ids.extend(str(i) for i in ids)

    escalated = routing_decisions(tier1_conf, tau0, window, delta)
    escalated_idx = [i for i, esc in enumerate(escalated) if esc]
    n = len(y_true)
    nan = float("nan")
    tier2_raw = [nan] * n
    tier2_cal = [nan] * n
    mc_var = [nan] * n
    tta_var = [nan] * n
    conformal_set: list[str | None] = [None] * n
    deferred = [False] * n

    t2_loader = DataLoader(
        Subset(dataset, escalated_idx), batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers,
    )
    pos = 0
    for images, _, _ in tqdm(t2_loader, desc="A13 tier2"):
        (cal, cal_total_var, cal_epi_var, cal_tta_var), (raw, _, _, _) = (
            predict_probs_uncertain_decomposed_at(
                tier2, images, mc_passes, tta_passes, cfg, device,
                temperatures=(temperature, 1.0),
            )
        )
        for b in range(cal.shape[0]):
            i = escalated_idx[pos]
            pos += 1
            tier2_cal[i] = float(cal[b, 1])
            tier2_raw[i] = float(raw[b, 1])
            # Binary softmax: both classes carry the same variance, so class 1 stands for either.
            mc_var[i] = float(cal_epi_var[b, 1])
            tta_var[i] = float(cal_tta_var[b, 1])
            pred_cls = int(cal[b].argmax().item())
            pred_set = cp.predict_set(cal[b : b + 1]) if cp is not None and cp.q_hat is not None else None
            conformal_set[i] = "|".join(pred_set) if pred_set is not None else None
            deferred[i] = float(cal_total_var[b, pred_cls]) > DEFERRAL_VARIANCE or (
                pred_set is not None and len(pred_set) > 1
            )

    return pd.DataFrame(
        {
            "image_id": image_ids,
            "y_true": y_true,
            "tier1_prob": tier1_prob,
            "escalated": escalated,
            "tier2_prob_raw": tier2_raw,
            "tier2_prob_cal": tier2_cal,
            "tiered_prob": [tier2_cal[i] if escalated[i] else tier1_prob[i] for i in range(n)],
            "conformal_set": conformal_set,
            "mc_var": mc_var,
            "tta_var": tta_var,
            "deferred": deferred,
        }
    )


def write_results(
    results_dir: str | Path,
    run_name: str,
    *,
    records: pd.DataFrame,
    summary: dict[str, Any],
    source: dict[str, Any],
    ece_bins: int = 15,
) -> Path:
    """Write ``<run_name>.json`` (metrics incl. the Table 4 calibration set) and the per-image records.

    ``records`` is the frame :func:`run_cascade` returns. It goes to ``<run_name>_predictions.csv``
    with a ``.source.json`` sidecar, so the pooled ECE and the single-pass analyses (Tables 5, 6
    and 10, Figure 3) can be recomputed for A13 without rerunning the cascade. The escalation and
    deferral rates are derived from the records; ``summary`` adds the remaining JSON fields.
    """
    y_true = records["y_true"].astype(int).tolist()
    y_probs = records["tiered_prob"].astype(float).tolist()
    assert_finite_probs(y_probs, run_name)
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = compute_all_metrics(y_true, y_probs, threshold=0.5)
    metrics["ece"] = expected_calibration_error(y_true, y_probs, n_bins=ece_bins)
    metrics.update(classwise_ece(y_true, y_probs, n_bins=ece_bins))
    metrics["brier"] = brier_score(y_true, y_probs)
    metrics["nll"] = negative_log_likelihood(y_true, y_probs)
    metrics["calibration_slope"], metrics["calibration_intercept"] = calibration_slope_intercept(
        y_true, y_probs
    )

    predictions_path = out_dir / f"{run_name}_predictions.csv"
    records.to_csv(predictions_path, index=False)
    write_source_sidecar(predictions_path, source)

    json_path = out_dir / f"{run_name}.json"
    payload = {
        "run_name": run_name,
        "percent_tier2": float(records["escalated"].mean() * 100),
        "flagged_for_review_rate": float(records["deferred"].mean()),
        **summary,
        "predictions": predictions_path.name,
        "source": source,
        "metrics": metrics,
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return json_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Tiered System")
    parser.add_argument('--run-name', type=str, required=True, help="MLflow run name")
    parser.add_argument('--dynamic-threshold', type=str2bool, default=False, help="Enable dynamic thresholding")
    parser.add_argument('--tier2-backbone', type=str, default="efficientnet_b4", choices=["efficientnet_b4", "ark_plus"],
                        help="Tier 2 model backbone type")
    parser.add_argument('--limit', type=int, default=None, help="Evaluate only the first N images (smoke runs; never for reported numbers)")
    parser.add_argument('--batch-size', type=int, default=16, help="Escalated images per Tier 2 batch")
    parser.add_argument('--micro-batch', type=int, default=256,
                        help="Max images per GPU forward (the VRAM knob)")
    parser.add_argument('--num-workers', type=int, default=2, help="DataLoader worker processes")
    parser.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True,
                        help="fp16 autocast for Tier 2 on CUDA (Tier 1 always runs in fp32)")
    settings = get_settings()
    add_seed_argument(parser, default=settings.evaluation.seed)
    args = parser.parse_args()
    seed_everything(args.seed)
    
    mlflow_on = setup_mlflow_local()
    if mlflow_on:
        try:
            mlflow.start_run(run_name=args.run_name)
        except Exception as exc:
            print(f"Warning: could not start MLflow run ({exc}); continuing without MLflow logging.")
            mlflow_on = False
    
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load Models
    tier1 = ModelFactory.create("mobilenet_v2", num_classes=2, pretrained=False).to(device)
    
    print(f"Loading Tier 2 model backbone: {args.tier2_backbone}...")
    tier2 = ModelFactory.create(args.tier2_backbone, num_classes=2, pretrained=False).to(device)
    
    tier1_path = 'outputs/models/best_tier1_mobilenet.pth'
    tier2_path = f'outputs/models/best_tier2_{args.tier2_backbone}.pth'
    if args.tier2_backbone == 'ark_plus' and not os.path.exists(tier2_path):
        fallback_path = 'outputs/models/best_tier2_arkplus.pth'
        if os.path.exists(fallback_path):
            tier2_path = fallback_path
    
    if not os.path.exists(tier1_path) or not os.path.exists(tier2_path):
        raise FileNotFoundError(
            f"Evaluation requires trained weights at {tier1_path} and {tier2_path}; "
            "refusing to report metrics from randomly initialised models."
        )
        
    if os.path.exists(tier1_path):
        load_model_weights(tier1, tier1_path, device)
    if os.path.exists(tier2_path):
        load_model_weights(tier2, tier2_path, device)
        
    tier1.eval()
    tier2.eval()
    
    # Post-hoc temperature scaling strictly on Validation Split BEFORE disjoint conformal q_hat
    eval_transform = ClassicalAugmentation(
        image_size=settings.data.image_size, is_training=False
    ).pipeline
    temperature = 1.0
    temp_path = (
        "outputs/results/temperature.pt"
        if args.tier2_backbone == "efficientnet_b4"
        else f"outputs/results/temperature_{args.tier2_backbone}.pt"
    )
    loaded_temp = False
    if os.path.exists(temp_path):
        try:
            temp_state = torch.load(temp_path, map_location="cpu", weights_only=False)
            if isinstance(temp_state, dict):
                saved_backbone = temp_state.get("backbone")
                raw_t = temp_state.get("temperature")
                if (
                    saved_backbone in (None, args.tier2_backbone)
                    and not isinstance(raw_t, bool)
                    and isinstance(raw_t, (int, float))
                    and math.isfinite(float(raw_t))
                    and float(raw_t) > 0.0
                ):
                    temperature = float(raw_t)
                    loaded_temp = True
                    print(f"Loaded Validation-Split temperature (T_cal={temperature:.4f})")
        except Exception as exc:
            print(f"Warning: could not load {temp_path} ({exc}); fitting on Validation Split.")

    val_csv = "data/processed/val.csv"
    if not loaded_temp:
        # Fail loudly: a silent T = 1.0 would publish raw Tier 2 probabilities as calibrated
        # ones and write that temperature into q_hat_<backbone>.pt, which A14/A14b read.
        if not os.path.exists(val_csv):
            raise SystemExit(f"Neither {temp_path} nor {val_csv} exists; cannot temperature-scale Tier 2.")
        print("Fitting post-hoc temperature scaling strictly on Validation Split (val.csv)...")
        val_dataset = NIHChestXrayDataset(csv_file=val_csv, transform=eval_transform)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
        _, fitted_temp = calibrate_temperature(tier2, val_loader, device)
        if not (math.isfinite(float(fitted_temp)) and float(fitted_temp) > 0.05):
            raise SystemExit(f"Validation-Split temperature fit diverged (T={fitted_temp}).")
        temperature = float(fitted_temp)
        os.makedirs(os.path.dirname(temp_path), exist_ok=True)
        torch.save(
            {"temperature": temperature, "backbone": args.tier2_backbone, "temperature_split": "val"},
            temp_path,
        )
        print(f"Fitted and saved Validation-Split temperature (T_cal={temperature:.4f}) to {temp_path}")

    # Conformal Predictor calibrated strictly on disjoint Calibration Split with temperature scaling.
    # Scope per backbone so ark_plus runs never overwrite EfficientNet's outputs/results/q_hat.pt.
    cp_path = (
        "outputs/results/q_hat.pt"
        if args.tier2_backbone == "efficientnet_b4"
        else f"outputs/results/q_hat_{args.tier2_backbone}.pt"
    )
    cp = ConformalPredictor(alpha=1.0 - settings.evaluation.conformal_coverage)

    need_calibration = True
    if os.path.exists(cp_path):
        try:
            probe = torch.load(cp_path, map_location="cpu", weights_only=False)
            saved_backbone = probe.get("backbone") if isinstance(probe, dict) else None
            if saved_backbone in (None, args.tier2_backbone):
                cp.load(cp_path)
                temp_matches = math.isclose(
                    cp.temperature, temperature, rel_tol=1e-3, abs_tol=1e-4
                )
                need_calibration = cp.q_hat is None or not temp_matches
                if not need_calibration:
                    print(
                        f"Conformal calibration loaded (q_hat={cp.q_hat:.4f}, "
                        f"T_cal={cp.temperature:.4f})"
                    )
                elif cp.q_hat is not None:
                    print(
                        f"Loaded conformal temperature ({cp.temperature:.4f}) differs from active "
                        f"Validation-Split T_cal ({temperature:.4f}); recalibrating."
                    )
        except Exception as e:
            print(f"Warning: could not load conformal calibration {cp_path} ({e}); recalibrating.")
    if need_calibration:
        # Calibrate only on the dedicated patient-disjoint calibration split.
        print(
            "No matching conformal calibration found. Calibrating on disjoint Calibration Split "
            f"with T_cal={temperature:.4f}..."
        )
        calibration_csv = "data/processed/calibration.csv"
        if os.path.exists(calibration_csv):
            cal_dataset = NIHChestXrayDataset(csv_file=calibration_csv, transform=eval_transform)
            cal_loader = DataLoader(cal_dataset, batch_size=32, shuffle=False)
            cp.calibrate(tier2, cal_loader, device, temperature=temperature)
            os.makedirs("outputs/results", exist_ok=True)
            torch.save(
                {
                    "q_hat": float(cp.q_hat) if cp.q_hat is not None else None,
                    "alpha": float(cp.alpha),
                    "temperature": float(cp.temperature),
                    "backbone": args.tier2_backbone,
                    "temperature_split": "val",
                    "conformal_split": "calibration",
                },
                cp_path,
            )
            print(f"Conformal q_hat saved to {cp_path} (q_hat={cp.q_hat:.4f})")

    # Load threshold (robust against an empty / corrupt restored JSON file)
    threshold_path = 'outputs/models/tier1_mobilenet_threshold.json'
    static_threshold = settings.model.confidence_threshold
    if os.path.exists(threshold_path):
        try:
            with open(threshold_path) as f:
                t_data = json.load(f)
            static_threshold = t_data.get('optimal_threshold', static_threshold)
        except (json.JSONDecodeError, ValueError, OSError) as e:
            print(f"Warning: could not parse {threshold_path} ({e}); using default threshold {static_threshold}.")
        
    window = settings.model.threshold_window_size
    delta = settings.model.threshold_delta if args.dynamic_threshold else 0.0
    mc_passes, tta_passes = settings.model.mc_dropout_passes, settings.model.tta_passes

    test_csv = 'data/processed/test.csv'
    if not os.path.exists(test_csv):
        raise SystemExit(f"{test_csv} not found - run preprocessing first.")
    test_dataset: NIHChestXrayDataset | Subset[Any] = NIHChestXrayDataset(
        csv_file=test_csv, transform=eval_transform
    )
    if args.limit is not None:
        test_dataset = smoke_subset(test_dataset, args.limit)
    cfg = EvalConfig(
        batch_size=args.batch_size, micro_batch=args.micro_batch, num_workers=args.num_workers,
        amp=args.amp, limit=args.limit, seed=args.seed,
    )
    print(
        f"Evaluating {len(test_dataset)} images (batch={cfg.batch_size} micro={cfg.micro_batch} "
        f"amp={cfg.amp and device.type == 'cuda'} mc={mc_passes} tta={tta_passes})..."
    )

    start = time.time()
    records = run_cascade(
        tier1, tier2, test_dataset, tau0=static_threshold, window=window, delta=delta,
        mc_passes=mc_passes, tta_passes=tta_passes, temperature=temperature,
        cp=cp if cp.q_hat is not None else None, cfg=cfg, device=device,
    )
    avg_inference_time = (time.time() - start) * 1000.0 / max(1, len(records))

    escalated = records[records["escalated"]]
    conformal_extra: dict[str, object] = {}
    if cp.q_hat is not None and len(escalated):
        p1 = escalated["tier2_prob_cal"].to_numpy(dtype=float)
        cp_report = cp.evaluate_predictions(
            [[1.0 - p, p] for p in p1], escalated["y_true"].astype(int).tolist(),
            split_name=f"{args.run_name}_test",
        )
        conformal_extra = {
            "conformal_q_hat": cp_report.q_hat,
            "conformal_empirical_coverage": cp_report.marginal_coverage,
            "conformal_avg_set_size": cp_report.avg_set_size,
            "conformal_singleton_rate": cp_report.singleton_rate,
            "conformal_two_class_rate": cp_report.two_class_abstention_rate,
            "conformal_empty_fallback_rate": cp_report.empty_fallback_rate,
            "conformal_coverage_class0": cp_report.coverage_class0,
            "conformal_coverage_class1": cp_report.coverage_class1,
        }

    temperature_note = (
        f"temperature-scaled (T={temperature:.3f}, fitted on val.csv)"
        if temperature != 1.0
        else "raw softmax"
    )
    source = result_source(
        "scripts/evaluate_tiered.py",
        [test_csv, tier1_path, tier2_path, threshold_path],
        routing={"mode": "dynamic" if args.dynamic_threshold else "static",
                 "tau0": static_threshold, "window": window, "delta": delta},
        passes={"mc": mc_passes, "tta": tta_passes},
        probabilities=(
            f"Tier 1 raw softmax (fp32); Tier 2 {temperature_note}; "
            "tier2_prob_raw is the same MC x TTA draws at T=1"
        ),
        avg_inference_time_ms="batched wall clock per image incl. data loading, not a latency",
        batching={"batch_size": cfg.batch_size, "micro_batch": cfg.micro_batch,
                  "amp": cfg.amp and device.type == "cuda"},
        limit=args.limit,
        seed=args.seed,
    )
    # The JSON doubles as the skip-existing marker for the ablation runner and keeps the
    # numbers after a Colab reset wipes the MLflow store.
    results_marker = write_results(
        "outputs/results",
        args.run_name,
        records=records,
        summary={
            "tier2_backbone": args.tier2_backbone,
            "dynamic_threshold": bool(args.dynamic_threshold),
            "temperature_val_fitted": temperature,
            "avg_inference_time_ms": avg_inference_time,
            **conformal_extra,
        },
        source=source,
        ece_bins=settings.evaluation.ece_bins,
    )
    payload = json.loads(results_marker.read_text(encoding="utf-8"))
    metrics = payload["metrics"]
    percent_tier2 = payload["percent_tier2"]
    print(f"Saved evaluation results to {results_marker}")

    print("\n--- Evaluation Results ---")
    print(f"Percent Tier 2: {percent_tier2:.2f}%")
    print(f"Avg Inference Time (batched wall clock): {avg_inference_time:.2f} ms")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

    if mlflow_on:
        mlflow.log_params({
            "dynamic_threshold": args.dynamic_threshold,
            "base_threshold": static_threshold,
            "temperature_val_fitted": temperature,
        })
        mlflow.log_metrics({
            "percent_tier2": percent_tier2,
            "avg_inference_time_ms": avg_inference_time,
            **metrics
        })

    if mlflow_on:
        mlflow.end_run()

if __name__ == '__main__':
    main()
