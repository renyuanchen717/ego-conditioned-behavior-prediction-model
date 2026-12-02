# E-NDPNet / ERD-6 training and validation dataset

This directory publishes exact split membership and conditioning/reactor metadata, not the underlying WOMD trajectories, maps, TFRecords or NDPNet feature caches. It is not a ready-to-train tensor dataset.

## Data provenance and composition

All physical trajectories are factual, native WOMD recordings. InterHub identifies the training source scenes; there is no TrajTok simulation or counterfactual trajectory synthesis in this dataset. Role augmentation changes which recorded influencer acts as conditioning ego, not the physical future.

| Split | Samples | Unique root scenes | Effective reactor target instances |
|---|---:|---:|---:|
| Training | 59,307 | 10,720 | 124,669 |
| Validation | 7,776 | 7,776 | 5,278 |

Training contains 8,235 eligible native-ego influencer samples and 51,072 influencer-as-ego augmentations. The parent dataset retained 11,136 original scenes and contained 62,208 samples; these are NOT the ERD-6 training counts. Eligibility requires outgoing annotated reactors, regular native 10 Hz timestamps, a complete conditioning future and compatible cached targets. No training sample has zero effective reactors.

Validation is the unchanged expanded Model D native WOMD holdout: 1,944 original scenes plus 5,832 additional scenes, without role augmentation. 3,768 samples have effective reactors; 4,008 have none. Zero-reactor scenes remain in the manifest but do not contribute to reactor-only metrics. Agent-instance counts are not unique physical-agent counts, and metric-specific valid counts can differ by horizon.

## Time, input and supervision

Each sample has 11 history/current states (1 second inclusive) and 80 future states (8 seconds), at 10 Hz. Conditioning uses the selected agent's recorded full 8-second future. Other-agent futures are supervision, not prediction inputs. Invalid target times remain masked. All valid agents remain scene context; only annotated outgoing reactors contribute ERD-6 training loss. A selected influencer need not be the actual autonomous SDC.

Frozen NDPNet supplies embeddings and native predictions. ERD-6 and its matched history-only baseline were trained from scratch; the official pretrained M2I relation predictor and NDPNet were not retrained on these manifests. E-NDPNet is the inference-time combination, not a separately jointly trained network.

## Relation labels: important limitation

The manifests contain local **M2I-style geometric annotations**, not official learned M2I relation-network predictions and not causal ground truth. The reconstructed labeling checks oriented-box overlap at asynchronous future timestamps, closest approach and pass/yield order. Earlier arrival is influencer, later arrival reactor; ambiguous ordering is excluded. Agents may have both roles. Training/validation labels use future geometry offline; deployment routes with the pretrained M2I relation network using its inference inputs. Do not pass these annotations into inference as oracle routing inputs.

## Public manifest schema

One JSON object per line:

- `sample_id`: unique role-conditioned sample identifier.
- `root_scene_id`: original WOMD Scenario ID; use it to locate the native record.
- `split_group_id`: source grouping retained for split auditing.
- `conditioning_id`: WOMD track ID of the conditioning agent, as a string (not track index).
- `reactor_ids`: offline annotated outgoing reactor track IDs.
- `augmentation`: `none` or `influencer_as_ego`.
- `effective_reactors`: annotated reactors that survive cache target/current/future validity checks.
- `missing_context_reactors`: annotated IDs absent from the model cache context.

Machine-specific paths, native trajectories/maps, features and physical-state labels are deliberately omitted. `summary.json` gives counts and SHA-256 hashes of both public and original local manifests. `training_config.json` preserves actual training settings.

## Splits and evaluation

Training and validation root-scene overlap is zero. Full driving-session isolation cannot be proven because source-session identities are unavailable. The historical validation expansion also reported pre-existing trajectory-anchor overlap between some retained validation scenes and a separate reserved test pool: do not interpret scene-ID disjointness as universal temporal independence from every benchmark.

Checkpoint selection uses validation reactor-only 8s minADE@6. Compare frozen NDPNet, conditional ERD-6 and the history-only decoder on identical targets at 3s/5s/8s using Top-1 ADE/FDE and minADE/minFDE@6. Offline annotation-gated diagnostics are not the same as learned-router E-NDPNet benchmark results.

Training: 30 epochs, seed 3407, global batch 4, AdamW learning rate 2e-4, weight decay 0.1. Every eligible sample is visited once per epoch using shuffled root-scene round-robin sampling. The unchanged NDPNet-inspired losses and remaining settings are documented in `../../docs/TRAINING.md` and `training_config.json`.

## Obtaining and reconstructing the data

1. Register and accept the license at https://waymo.com/open/terms/ and obtain the native Motion Dataset through https://waymo.com/open/download/.
2. Run `python datasets/erd6/materialize_native.py --source /your/native_womd --output /your/erd6_native` with TensorFlow and `waymo-open-dataset` protobufs installed. Supply uncompressed native Scenario TFRecord shards, not the alternative tf.Example representation. The script scans recursively, extracts required original records and writes role-conditioned manifests. It fails if any required source scene is missing.
3. Preserve each extracted record's original SDC and use the emitted manifest's `conditioning_id` explicitly in the feature adapter. Resolve track ID to track index; recenter features for every conditioning agent. Reusing the original-SDC embedding for a reassigned ego is incorrect.
4. Extract features with the same frozen NDPNet checkpoint and preprocessing as training, align valid masks and agent IDs, and apply reactor-only training supervision. The script materializes native records and metadata only; it does not claim to recreate model caches or train the model.

The repository does not redistribute the complete native dataset. WOMD copies/modifications require distribution restricted to registered users who accepted its terms. A public GitHub repository does not enforce that restriction. See https://waymo.com/open/terms/.

This dataset documentation and associated research were made using the Waymo Open Dataset, provided by Waymo LLC under the Waymo Dataset License Agreement for Non-Commercial Use. Access and use are governed by those terms. Metadata does not grant rights to the underlying WOMD data.
