# ERD-6 training and validation

The evaluated decoder was trained from scratch on 59,307 eligible influencer-conditioned samples, with 7,776 validation samples. NDPNet features/trajectories remained frozen. No raw data or caches are included here. Training relation annotations were M2I-style geometric weak labels; they were **not** the online learned M2I relation network's outputs. Validation annotation-gated metrics are diagnostics, not deployment-routing accuracy.

Conditional and history-only models used the same shuffled scene-balanced full-epoch batches, seed 3407, 30 epochs, two-GPU DDP, global batch 4, AdamW lr=2e-4, weight_decay=0.1, cosine schedule and gradient clipping=2.0. Configuration and the exact native-style objective are included.

The objective selects a best mode by valid trajectory displacement, applies native proposal/refinement NLL and motion-consistency terms, then sigmoid focal classification with matched-alternative masking. It is not a new 12-mode probability-head experiment. The native heading/output_head convention was preserved and is recorded in `configs/erd6_training.json`.

`src/erd6/data.py` defines the required cache schema. `ERD6_DATA_ROOT/train.jsonl` and `val.jsonl` must contain local cache paths, labels_path, reactor_ids and root_scene_id. Cache tensors contain frozen features, native six-mode outputs, complete ego plan and validity masks; auxiliary label tensors supply agent IDs, headings and velocities. `research_reference/erd6` preserves the original extraction/audit logic and requires adapting local data locations. It is not an automatic dataset downloader.

Prepare and audit these authorized caches before training. The training script intentionally requires the data/implementation/smoke audit files used in the original workflow; do not bypass these checks with fabricated files. Copy `configs/erd6_training.json` to the data root as `config.json`. After reproducing the original preparation/audits:

```bash
export ERD6_DATA_ROOT=/path/to/prepared/ERD6
PYTHONPATH=src:$PYTHONPATH torchrun --standalone --nproc_per_node=2 scripts/train_erd6.py
```

This release provides the trained artifacts, inference-ready module and training/objective reference. End-to-end cache regeneration on a clean machine has not been rerun as part of packaging.
