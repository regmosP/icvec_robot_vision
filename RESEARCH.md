# ICVEC research prototype

**Working name:** Instruction-Conditioned View-consistent Evidence Calibration
(ICVEC). This is a research hypothesis and implementation scaffold, not a
claim that an accuracy gain has already been measured.

## Research question

Can instruction attributes, instance masks, and RGB-D geometry from multiple
views be calibrated together to reduce wrong-object selection and 3D target
localization error in robot manipulation?

The closest prior work means the contribution cannot be “combine Grounding
DINO, SAM, RGB-D, an LLM, and a robot policy.” EXAONE-VLA already filters
Grounding DINO proposals with LLM semantic consistency and selectively applies
SAM 2. ActiveVLA already studies task-critical regions, multiple views, and 3D
zoom for precise manipulation. ICVEC instead makes **cross-view instance
evidence calibration for detection precision** the central hypothesis. Whether
that distinction is novel enough must be checked against the full papers,
supplements, code, and later literature before submission.

## Pipeline

1. Parse the instruction into a validated record: canonical target class,
   visual attributes, relation, and reference object. LLM output is data, not
   control: it cannot produce coordinates or robot commands.
2. Run a text-conditioned detector (for example Grounding DINO) and segmenter
   (for example SAM 2). Map each mask's valid depth pixels into the robot/world
   frame using calibrated camera intrinsics and extrinsics.
3. Supply detector score, semantic/attribute/relation match scores, visibility,
   depth quality, and the robust 3D centroid to `Candidate`.
4. Associate same-class candidates across views with covariance-aware
   Mahalanobis costs, appearance embeddings, and global one-to-one assignment.
   Fuse measurement uncertainty while preserving a non-averaging calibration
   uncertainty floor.
5. Fit a split-conformal selector on scene-level calibration examples. Return a
   target only when the prediction set is a singleton; otherwise abstain and
   request another observation or human confirmation.
6. Give the selected target and the original observation to the VLA. The VLA
   generates the manipulation action. Verify the outcome visually.

## Algorithm and equations

For candidate observation `i`, let `s_det` be detector confidence, `s_sem` the
canonical-class match, `s_attr` the instruction-attribute match, `s_rel` the
relation-to-reference match, `v_i` visibility, and `q_i` depth quality. Scores
other than `s_det` are in `[0,1]`. The LLM can provide a structured attribute
interpretation, but similarity/match scores should come from a grounded
vision-language or deterministic verifier and must be calibrated on labeled
robot data. `e_i` is a normalized appearance embedding. `q_box` and `q_mask`
are predicted localization and mask quality, not test-time ground-truth IoU.

Back-project a valid mask pixel `(u,v)` with depth `z` and camera intrinsics
`(f_x,f_y,c_x,c_y)`:

```text
p_camera = ((u-c_x) z/f_x, (v-c_y) z/f_y, z, 1)^T
p_world  = T_world_camera p_camera
```

The per-view object center is the coordinate-wise median of valid world points,
which is less sensitive than the mean to depth-edge outliers. Let `Σ_i` be the
centroid covariance estimated from depth noise and mask support, and
`Σ_cal` the camera/hand-eye calibration covariance. Associate same-class
observations using:

```text
C_ij = Σ_i + Σ_j + Σ_cal
d²_ij = (μ_i - μ_j)^T C_ij^-1 (μ_i - μ_j)
cost_ij = d²_ij + λ_app(1 - cos(e_i,e_j)) + λ_attr Δ_attr + λ_rel Δ_rel
```

For a pixel with depth `z`, the local RGB-D measurement covariance can be
propagated from pixel/depth noise with:

```text
J = [[z/f_x, 0, (u-c_x)/f_x],
     [0, z/f_y, (v-c_y)/f_y],
     [0, 0, 1]]
Σ_point,world = R_world_camera J Σ_(u,v,z) J^T R_world_camera^T
```

The caller should robustly aggregate point uncertainty over the mask and keep
camera/hand-eye calibration uncertainty separate as the common-mode floor.
The reference implementation accepts the resulting centroid covariance; its
depth-quality fallback is only a convenience prior and is not sensor-derived.

Reject edges above a chi-square gate or an absolute physical-distance sanity
gate, then use an augmented Hungarian cost matrix to find one-to-one matches
for each camera view. Unmatched candidates start new instance hypotheses. A
soft attribute/relation/appearance disagreement penalty breaks geometric ties;
appearance cost is omitted when embeddings are unavailable. For group `G`, fuse
independent measurement centers by precision weighting, compute view support
`V_G = |unique_views(G)| / |all_views|`, and geometric agreement from
normalized Mahalanobis residuals. The implementation accepts an explicit
centroid covariance; its depth-quality-based covariance is only a cold-start
fallback.

For a new measurement `j` added to a track estimate `G`, the Gaussian fusion
update is:

```text
Σ_G' = (Σ_G^-1 + Σ_j^-1)^-1
μ_G' = Σ_G' (Σ_G^-1 μ_G + Σ_j^-1 μ_j)
Σ_reported = Σ_G' + Σ_cal
```

The last line preserves shared calibration uncertainty as a floor instead of
letting repeated views average it away. The current API uses an isotropic
calibration error; a deployment should provide a full covariance and account
for camera-specific correlated errors where possible.

Aggregate detector, semantic, attribute, relation, visibility, and depth scores
with the median across group members so one overconfident view cannot dominate.
The feature vector is:

```text
x_G = [ logit(median(s_det)), median(s_sem), median(s_attr),
        median(s_rel), V_G, g_G, median(v), median(q),
        median(q_box), median(q_mask) ]
P(target | G, instruction) = sigmoid((w^T x_G + b) / T)
```

`w`, `b` are learned by logistic loss on labeled training examples; `T` is a
temperature fitted on a disjoint calibration split. The code includes
transparent cold-start weights only so the pipeline can be exercised before
training; those weights are not evidence of accuracy. Choose the decision
threshold or conformal significance level without tuning on the test split.
During fitting, the implementation standardizes feature scales using only the
training split and persists those means/scales in the calibrator object.

For split conformal rejection, each scene-level calibration example records
candidate probabilities and the index of the true target (`-1` if missed). The
nonconformity score is `a_k = 1 - p_k(true)`; use the finite-sample quantile
`q = a_(ceil((n+1)(1-alpha)))`, and include candidate `j` if `1-p_j <= q`.
Select only a singleton prediction set; empty or multi-candidate sets cause
abstention. Under exchangeability, this targets marginal inclusion coverage of
the true target. It does **not** guarantee conditional precision among accepted
actions, and missed-target calibration examples should be retained. If the
finite-sample quantile is 1, the implementation abstains because the set is
uninformative.

Runtime usage is `selected, decision = select_singleton(ranked_hypotheses,
selector)`. A `None` selection must route to a new camera observation or an
explicit fallback policy, not directly to the grasp controller.

## Iteration log

1. **Initial pass — weighted evidence ranking.** Combine detector confidence
   with instruction-conditioned semantic scores. Review found that a single
   view and uncalibrated confidence could dominate, so this alone was not a
   defensible precision method.
2. **Second pass — cross-view RGB-D instance fusion.** Add mask-depth
   back-projection, robust 3D centers, unique-view grouping, and a geometric
   consistency feature. Reject 2D-only cross-camera matching because camera
   viewpoints differ and similar objects can overlap in image coordinates.
3. **Third pass — calibration and abstention.** Add labeled logistic
   calibration and a validation-selected precision operating point. Add
   abstention when no candidate meets the target; keep the test set untouched.
   This is safer for a precision-first objective and avoids presenting a
   hand-tuned score as a probability.
4. **Fourth pass — uncertainty-aware association.** Replace the fixed-radius
   greedy merge with covariance-aware Mahalanobis gating and a global Hungarian
   assignment, including calibration uncertainty and unmatched-track costs.
   This reduces over-merging when same-class objects are close or depth quality
   differs by view.
5. **Fifth pass — conformal singleton selection.** Add a scene-level
   split-conformal candidate set and abstain unless exactly one candidate
   remains. State the exchangeability and candidate-recall assumptions and do
   not describe marginal coverage as conditional precision.
6. **Sixth pass — appearance and common-mode uncertainty.** Add visual
   embeddings to the global assignment cost, separate measurement covariance
   from camera-alignment uncertainty, and preserve the latter as a final
   covariance floor.
7. **Seventh pass — localization and mask quality.** Add separate predicted
   box-localization and mask-quality features to target ranking. These scores
   must be predicted at runtime; ground-truth IoU is only for training labels
   and offline evaluation.
8. **Eighth pass — stable fitting and input checks.** Standardize mixed-scale
   features before logistic fitting, preserve the standardization parameters for
   inference, and reject non-finite scores, malformed boxes, and non-binary
   calibration labels early.

These are code/design iterations, not empirical optimization runs. There is no
project dataset, baseline, robot, or installed Python runtime available in the
workspace, so no empirical gain or executable test result is claimed. Further
choices such as covariance estimation, embedding model, thresholds, quality
heads, and conformal calibration cannot be optimized responsibly without
scene-level training/calibration/test data.

## Evaluation needed for a conference-quality result

- Compare Grounding DINO alone; detector + SAM; detector + LLM reranking;
  detector + RGB-D geometry; greedy Euclidean association; covariance-aware
  Hungarian association; and full ICVEC with conformal rejection, keeping the
  detector checkpoint, camera, data split, and robot policy fixed.
- Include same-category distractors, attribute swaps, occlusion, lighting,
  depth holes, camera pose changes, and unseen instances. Split by scene/object
  instance, not random adjacent frames.
- Primary perception metrics: precision at fixed recall, AP@[.5:.95],
  instruction-target selection accuracy, mask IoU, and 3D center error. Report
  calibration with Brier score/ECE and precision confidence intervals.
- Downstream metrics: grasp success and task success. Secondary efficiency
  metrics: end-to-end latency and detector/VLA calls. Do not claim better
  detector precision solely from task success.
- Run ablations for cross-view fusion, appearance cost, relation score,
  localization/mask quality, calibration uncertainty, and abstention. Use
  multiple seeds and paired scene-level tests.

## Related work found by the 2026-11-28 cutoff

- [EXAONE-VLA](https://www.mdpi.com/2076-3417/16/5/2600): LLM semantic
  consistency filtering of Grounding DINO candidates, selective SAM 2
  segmentation, and hierarchical operation.
- [ActiveVLA (CVPR 2026)](https://openaccess.thecvf.com/content/CVPR2026/html/Liu_ActiveVLA_Injecting_Active_Perception_into_Vision-Language-Action_Models_for_Precise_3D_Robotic_Manipulation_CVPR_2026_paper.html):
  task-critical regions, view selection, and 3D zoom for precise manipulation.
- [AnomNOVIC](https://arxiv.org/abs/2606.26829): open-vocabulary detection in
  robot-object interaction, with prompted versus prompt-free evaluation.
- [Learnable Conformal Prediction (ICRA 2026)](https://ieeexplore.ieee.org/abstract/document/11697249/)
  and [Probabilistic Object Detection with Conformal Prediction (PMLR 2026)](https://proceedings.mlr.press/v329/ries26a.html):
  relevant calibration and uncertainty work; their guarantees do not by
  themselves establish conditional precision for robot target selection.

This is a targeted literature check, not a guarantee that no other group has
used the exact variant. Search arXiv, IEEE/ACM proceedings, Google Scholar,
patents, and recent workshop/preprint material again before claiming novelty.

## Code

The model-agnostic implementation is in `icvec_robot_vision/icvec.py`. Detector,
segmenter, text/attribute scoring, camera calibration, and LLM JSON parsing are
intentionally adapters rather than silently assumed dependencies. Input world
coordinates must share one calibrated robot/world frame.

## Training and inference implementation

The repository includes executable ICVEC training and candidate-level
inference entry points:

```powershell
python -m icvec_robot_vision.train --input data/candidates.jsonl --output artifacts/icvec.json --alpha 0.05
python -m icvec_robot_vision.infer --model artifacts/icvec.json --input data/inference.jsonl --output outputs/predictions.jsonl
```

The training file must be JSONL with scene-level rows and three disjoint splits:
`train`, `temperature`, and `conformal`. Keep complete scenes and object
instances in only one split. Each row has a unique `scene_id`, a
`target_instance_id`, optional `total_views`, and a `candidates` array. Target
instance IDs must remain consistent across camera views. The train and
temperature splits must each produce both positive and negative fused
hypotheses. Conformal rows with a missed target keep the target ID but no
candidate has that ID; the score is recorded as worst-case nonconformity.

Candidate fields are the `Candidate` constructor fields in
`icvec_robot_vision/icvec.py`, plus an `instance_id` training label. Minimum required
fields are `view_id`, canonical `class_name`, `bbox_xyxy`, and `detector_score`.
For usable cross-view matching, also supply `centroid_world`,
`centroid_covariance_m2` (measurement covariance, excluding shared calibration
uncertainty), and comparable `appearance_embedding` values. The remaining
scores are numeric values in `[0,1]`. Example row:

```json
{"scene_id":"scene-0001","split":"train","target_instance_id":"mug-A","total_views":2,"candidates":[{"instance_id":"mug-A","view_id":"front","class_name":"mug","bbox_xyxy":[20,30,100,140],"detector_score":0.92,"semantic_match":0.95,"attribute_match":0.98,"relation_match":0.90,"visibility":0.95,"depth_quality":0.90,"localization_quality":0.88,"mask_quality":0.93,"centroid_world":[0.42,0.10,0.31],"centroid_covariance_m2":[[0.0001,0,0],[0,0.0001,0],[0,0,0.0002]],"appearance_embedding":[0.8,0.2,0.1]}]}
```

Training performs feature standardization and logistic binary calibration on
`train`, temperature fitting on `temperature`, and split-conformal threshold
selection on `conformal`. It writes a JSON model artifact that contains learned
weights, feature means/scales, temperature, conformal threshold, and association
settings. Inference loads that artifact, fuses candidates, ranks hypotheses,
and only returns `accepted: true` when conformal selection is a singleton.

### Environment

- Python 3.9 or newer.
- Runtime and training dependencies: Python standard library only; no PyTorch,
  NumPy, CUDA, or network access is required by this calibration/fusion layer.
- Run commands from the repository root so `icvec_robot_vision` is importable.
- The input candidate JSONL must already be produced by upstream detector,
  segmenter, language/attribute verifier, RGB-D deprojection, and camera
  calibration adapters. This repository does **not** include or train Grounding
  DINO, SAM, an LLM/VLM, or a VLA policy. The provided training code trains the
  ICVEC ranking/calibration layer only; the provided inference code performs
  ICVEC inference over candidate evidence, not raw-image end-to-end perception.

The project has no bundled dataset or trained detector checkpoints. For a
real run, use scene-disjoint data and fit quality scores without using test-time
ground-truth IoU. Report detector metrics separately from target-selection and
robot-task metrics.
