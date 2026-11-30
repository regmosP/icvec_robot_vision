"""Train the ICVEC evidence calibrator and split-conformal selector.

The detector, segmenter, and VLM/LLM produce candidate evidence upstream. This
command trains the ICVEC fusion/calibration layer from that candidate JSONL.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Sequence, Tuple

from .dataio import candidates_from_scene, read_jsonl, save_model, target_index
from .icvec import Calibrator, SplitConformalSelector, rank_instances


def _association_config(scene: Dict[str, Any]) -> Dict[str, float]:
    return {
        "association_gate_chi2": float(scene.get("association_gate_chi2", 11.34)),
        "calibration_sigma_m": float(scene.get("calibration_sigma_m", 0.003)),
        "max_association_distance_m": float(scene.get("max_association_distance_m", 0.10)),
        "appearance_weight": float(scene.get("appearance_weight", 2.0)),
    }


def _scene_features(scene: Dict[str, Any], association: Dict[str, float]):
    return rank_instances(
        candidates_from_scene(scene),
        calibrator=Calibrator(),  # features do not depend on fitted weights
        total_views=scene.get("total_views"),
        association_gate_chi2=association["association_gate_chi2"],
        calibration_sigma_m=association["calibration_sigma_m"],
        max_association_distance_m=association["max_association_distance_m"],
        appearance_weight=association["appearance_weight"],
    )


def train(input_path: str, output_path: str, alpha: float = 0.05,
          epochs: int = 800, learning_rate: float = 0.025,
          l2: float = 1e-3) -> Dict[str, Any]:
    rows = list(read_jsonl(input_path))
    splits = {name: [row for row in rows if row.get("split") == name]
              for name in ("train", "temperature", "conformal")}
    missing = [name for name, values in splits.items() if not values]
    if missing:
        raise ValueError("JSONL must have non-empty train, temperature, and conformal splits; missing: "
                         + ", ".join(missing))
    if any(row.get("scene_id") is None for row in rows):
        raise ValueError("every scene requires a unique scene_id")
    scene_ids = [str(row["scene_id"]) for row in rows]
    if len(scene_ids) != len(set(scene_ids)):
        raise ValueError("scene_id values must be unique across train/temperature/conformal splits")
    association_config = _association_config(rows[0])
    for scene in rows:
        if _association_config(scene) != association_config:
            raise ValueError("association parameters must be identical across all dataset splits")

    train_examples = []
    for scene in splits["train"]:
        target = scene.get("target_instance_id")
        if target is None:
            raise ValueError("train scenes require target_instance_id labels")
        hypotheses = _scene_features(scene, association_config)
        for hypothesis in hypotheses:
            positive = int(any(str(c.metadata.get("instance_id")) == str(target)
                               for c in hypothesis.members))
            train_examples.append((hypothesis.feature_vector, positive))
    calibrator = Calibrator().fit(train_examples, epochs=epochs,
                                  learning_rate=learning_rate, l2=l2)

    temperature_examples = []
    for scene in splits["temperature"]:
        if scene.get("target_instance_id") is None:
            raise ValueError("temperature scenes require target_instance_id labels")
        for hypothesis in _scene_features(scene, association_config):
            positive = int(any(str(c.metadata.get("instance_id")) == str(scene["target_instance_id"])
                               for c in hypothesis.members))
            temperature_examples.append((hypothesis.feature_vector, positive))
    calibrator.fit_temperature(temperature_examples)

    conformal_examples: List[Tuple[Sequence[float], int]] = []
    for scene in splits["conformal"]:
        if scene.get("target_instance_id") is None:
            raise ValueError("conformal scenes require target_instance_id labels; misses use an absent id")
        hypotheses = _scene_features(scene, association_config)
        hypotheses.sort(key=lambda h: calibrator.probability(h.feature_vector), reverse=True)
        probabilities = [calibrator.probability(h.feature_vector) for h in hypotheses]
        true_index = target_index(hypotheses, scene["target_instance_id"])
        conformal_examples.append((probabilities, true_index))
    selector = SplitConformalSelector(alpha).fit(conformal_examples)
    save_model(output_path, calibrator, selector, association_config)
    return {
        "train_scenes": len(splits["train"]),
        "temperature_scenes": len(splits["temperature"]),
        "conformal_scenes": len(splits["conformal"]),
        "candidate_training_rows": len(train_examples),
        "temperature_rows": len(temperature_examples),
        "conformal_threshold": selector.threshold,
        "conformal_alpha": selector.alpha,
        "model_path": output_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="scene-level candidate JSONL")
    parser.add_argument("--output", required=True, help="output ICVEC model JSON")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--learning-rate", type=float, default=0.025)
    parser.add_argument("--l2", type=float, default=1e-3)
    args = parser.parse_args()
    print(train(args.input, args.output, args.alpha, args.epochs, args.learning_rate, args.l2))


if __name__ == "__main__":
    main()
