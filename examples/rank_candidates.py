"""Minimal API example; scores are illustrative inputs, not experiment data."""

from icvec_robot_vision import Candidate, Calibrator, rank_instances


candidates = [
    Candidate(
        view_id="front", class_name="mug", bbox_xyxy=(40, 20, 150, 170),
        detector_score=0.91, semantic_match=0.94, attribute_match=0.98,
        relation_match=0.90, visibility=0.95, depth_quality=0.93,
        localization_quality=0.90, mask_quality=0.94,
        appearance_embedding=(0.9, 0.1, 0.2),
        centroid_world=(0.42, 0.10, 0.31),
    ),
    Candidate(
        view_id="wrist", class_name="mug", bbox_xyxy=(75, 35, 205, 205),
        detector_score=0.86, semantic_match=0.92, attribute_match=0.96,
        relation_match=0.88, visibility=0.82, depth_quality=0.87,
        localization_quality=0.84, mask_quality=0.91,
        appearance_embedding=(0.88, 0.12, 0.22),
        centroid_world=(0.43, 0.10, 0.32),
    ),
]

# In a real run, fit weights on labeled training examples, fit temperature on
# a separate calibration split, and set the acceptance threshold on validation.
calibrator = Calibrator()
ranked = rank_instances(candidates, calibrator, total_views=2)
for hypothesis in ranked:
    print(hypothesis.class_name, round(hypothesis.probability, 4),
          hypothesis.centroid_world, len(hypothesis.members))
