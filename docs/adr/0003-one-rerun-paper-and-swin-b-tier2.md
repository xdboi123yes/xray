# The patient-disjoint rerun is the only paper, and its Transformer Tier 2 is called Swin-B

Status: accepted

The fallback revision without the rerun (formerly "Track A") was deleted, so the patient-disjoint rerun is now the only manuscript and pipeline, and nothing is named by track. The rerun trained its Transformer Tier 2 from timm's ImageNet Swin-B weights (ImageNet-22k, fine-tuned on ImageNet-1k): the Ark+ chest-radiograph checkpoint was never downloaded. The paper therefore calls the model Swin-B and cites Ark+ only as related and future work, rather than claiming domain pretraining it did not use.

## Considered Options

- Keep the "Ark+ Swin" name and add a disclosure: misleading wherever a reader skips the disclosure.
- Retrain the three Swin models from the Ark+ checkpoint: about 20 L4 hours, and every Swin number would change.
- Rename to Swin-B in every reader-facing place (chosen): the numbers stay valid as published.

## Consequences

- Code and pinned result files keep the internal backbone key `ark_plus` and run names such as `A13_Tiered_ArkPlus`: renaming them would change the SHA-256 digests the release manifest pins. Figure labels come from `scripts/ablation_spec.py`, not from `ablation.json`.
- The model loader still accepts Ark+ weights (`outputs/models/ark_plus_swin_base.pth`), so a future domain-pretrained run needs no code change.
