# Exact evaluated weights

ERD-6 conditional and history-only best checkpoints are in `checkpoints/erd6`. Both selected epoch 30 using validation reactor 8s minADE@6, not planning test results. Conditional selection value: 0.9628665731m; history-only: 1.0596749465m. Each state dictionary contains 1,321,873 elements. `results/erd6` provides complete validation metrics.

## Frozen NDPNet

Official code: https://github.com/HuaHu-yizhou/NDPNet
Official weights: https://huggingface.co/Pahok/NDPNet
Required checkpoint SHA256:

    c437f3148045b6391a030104bf16005e2d41bee2bb208382fe44fed62413335a

Expected configuration: output_dim=2, num_historical_steps=11, num_future_steps=80. Obtain the official artifact and set `NDPNET_CHECKPOINT`. A different hash is rejected; do not silently substitute a newer release.

## Frozen M2I relation predictor

Official code: https://github.com/Tsinghua-MARS-Lab/M2I
Official relation archive URL used locally:
https://drive.usercontent.google.com/download?id=1Ln_zjQ3Nnv20-w906-BxILw7cfTMa3eb&export=download&confirm=t

Extract `m2i.relation.v2v/model_save/model.25.bin` and set `M2I_CHECKPOINT`.
Required SHA256:

    f8ee2780db3129b0fb1afeba98ece25955e262317633018a39fadcdea6039107

NDPNet and M2I weights are not rehosted in this release. Download through the official sources and comply with their applicable terms. Project-trained ERD-6 weights are provided directly.

The 128-entry vocabulary is a learned cluster-prototype asset, not a dump of the source training dataset. `assets/vocabulary/vocabulary.npz` is the exact evaluated artifact; its source hash is in provenance.
