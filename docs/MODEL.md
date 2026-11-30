# E-NDPNet and planner workflow

Given scene history H, map M and an 8s ego candidate E, frozen NDPNet computes six native agent modes, native mode probabilities and scene embeddings. History is 11 states at 10Hz (1 second plus the current state). Future is 80 states at 10Hz.

M2I's learned relation network predicts ordered pair classes: smaller-ID influencer, larger-ID influencer, or no relation. The online adapter deterministically constructs pair ordering; unsupported agent types and unavailable histories fall back to native NDPNet. Routing is predicted from history/map; offline relation labels are never inference inputs.

ERD-6 uses frozen agent/map embeddings, the supplied full ego plan, target-relative geometry and agent–agent attention. Its six learned queries produce four recurrent 2s stages; spatial map attention and full-path refinement produce six 8s trajectories, scales and logits. Softmax yields six probabilities. No new modes are concatenated with native modes: **each target uses six native modes OR six conditional modes**.

For target i:

    P_i = P_ERD6(Y_i | H,M,E)  if predicted ego→i relation
          P_NDPNet(Y_i | H,M) otherwise

The planner uses each target's highest-probability trajectory. These are marginal predictions; there is no learned joint distribution across agents. M2I is a pairwise relation classifier, not a causal oracle and not an explicit multi-hop propagation module.

RTV/RTV-G steps:
1. Generate the native 15 PDM candidates, bounded timing refinements, topology-expanded proposals and 128 vocabulary proposals.
2. Track candidate references with the PDM simulator. Transform ego center paths into the conditional model's scene frame.
3. Extract frozen NDPNet features once per planning step; predict relations, then conditional Top-1 forecasts per ego candidate.
4. Construct occupancy and score collision, TTC, progress, drivable area, direction and comfort. Additional observed/CV/native stress checks can rerank candidates.
5. Apply the existing official emergency-brake mechanism and issue a trajectory. Replan at 10Hz simulation time.

RTV-G changes occupancy geometry compared with RTV; it does not change trained weights. Historical RTV/RTV-G execute the tracked references as their original implementation did. Later single-pass execution fixes belong to the separate experimental lineage, not these reported 8s runs. This limitation is preserved for honest reproduction rather than silently patched while retaining old scores.

The explicit Euclidean distance-to-goal term is absent in published RTV/RTV-G 8s scores. Only the experimental centerline4 variant adds a clipped distance-reduction reward (weight 0.1, scale 20m, 4s endpoint); it is not mathematically identical to the RAD paper's linear goal cost.
