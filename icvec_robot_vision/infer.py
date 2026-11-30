"""Run ICVEC ranking and singleton conformal selection on candidate JSONL."""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List

from .dataio import candidates_from_scene, load_model, read_jsonl
from .icvec import rank_instances, select_singleton


def infer_scene(scene: Dict[str, Any], calibrator, selector, association) -> Dict[str, Any]:
    hypotheses = rank_instances(
        candidates_from_scene(scene), calibrator=calibrator,
        total_views=scene.get("total_views"),
        association_gate_chi2=association["association_gate_chi2"],
        calibration_sigma_m=association["calibration_sigma_m"],
        max_association_distance_m=association["max_association_distance_m"],
        appearance_weight=association["appearance_weight"],
    )
    selected, decision = select_singleton(hypotheses, selector)
    return {
        "scene_id": scene.get("scene_id"),
        "accepted": selected is not None,
        "selected_hypothesis_index": decision.selected_index,
        "prediction_set": list(decision.prediction_set),
        "conformal_threshold": decision.nonconformity_threshold,
        "hypotheses": [
            {
                "class_name": h.class_name,
                "probability": h.probability,
                "centroid_world": h.centroid_world,
                "centroid_covariance_m2": h.centroid_covariance_m2,
                "view_support": h.view_support,
                "geometry_consistency": h.geometry_consistency,
                "instance_ids": [c.metadata.get("instance_id") for c in h.members],
            }
            for h in hypotheses
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="trained ICVEC model JSON")
    parser.add_argument("--input", required=True, help="scene-level candidate JSONL")
    parser.add_argument("--output", help="write JSONL here; stdout if omitted")
    args = parser.parse_args()
    calibrator, selector, association = load_model(args.model)
    outputs = [infer_scene(scene, calibrator, selector, association)
               for scene in read_jsonl(args.input)]
    lines = "\n".join(json.dumps(row) for row in outputs)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as stream:
            stream.write(lines + ("\n" if lines else ""))
    else:
        print(lines)


if __name__ == "__main__":
    main()
