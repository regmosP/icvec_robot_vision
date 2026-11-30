"""JSONL dataset and model-artifact helpers for the ICVEC reference pipeline."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Sequence, Tuple

from .icvec import Calibrator, Candidate, SplitConformalSelector


def read_jsonl(path: str) -> Iterator[Dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            try:
                value = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: each JSONL row must be an object")
            yield value


def candidate_from_dict(raw: Dict[str, Any]) -> Candidate:
    values = dict(raw)
    instance_id = values.pop("instance_id", None)
    metadata = dict(values.pop("metadata", {}) or {})
    if instance_id is not None:
        metadata["instance_id"] = str(instance_id)
    for key in ("bbox_xyxy", "centroid_world", "appearance_embedding"):
        if values.get(key) is not None:
            values[key] = tuple(values[key])
    if values.get("centroid_covariance_m2") is not None:
        values["centroid_covariance_m2"] = tuple(tuple(row) for row in values["centroid_covariance_m2"])
    values["metadata"] = metadata
    try:
        return Candidate(**values)
    except TypeError as exc:
        raise ValueError(f"invalid candidate fields: {exc}") from exc


def candidates_from_scene(scene: Dict[str, Any]) -> List[Candidate]:
    rows = scene.get("candidates")
    if not isinstance(rows, list):
        raise ValueError("each scene must contain a candidates list")
    return [candidate_from_dict(row) for row in rows]


def target_index(hypotheses: Sequence[Any], target_instance_id: Any) -> int:
    """Find fused hypothesis containing the labeled target; -1 means missed."""
    if target_instance_id is None:
        return -1
    target = str(target_instance_id)
    for index, hypothesis in enumerate(hypotheses):
        if any(str(candidate.metadata.get("instance_id")) == target
               for candidate in hypothesis.members):
            return index
    return -1


def save_model(path: str, calibrator: Calibrator, selector: SplitConformalSelector,
               association: Dict[str, float]) -> None:
    if selector.threshold is None:
        raise ValueError("selector must be fitted before saving the model")
    payload = {
        "format": "icvec-model-v1",
        "weights": calibrator.weights,
        "bias": calibrator.bias,
        "temperature": calibrator.temperature,
        "feature_means": calibrator.feature_means,
        "feature_scales": calibrator.feature_scales,
        "conformal_alpha": selector.alpha,
        "conformal_threshold": selector.threshold,
        "association": association,
    }
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_model(path: str) -> Tuple[Calibrator, SplitConformalSelector, Dict[str, float]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("format") != "icvec-model-v1":
        raise ValueError("unsupported or missing ICVEC model format")
    calibrator = Calibrator(payload["weights"], payload["bias"], payload["temperature"])
    means, scales = payload["feature_means"], payload["feature_scales"]
    if len(means) != len(calibrator.weights) or len(scales) != len(calibrator.weights):
        raise ValueError("model feature normalization shape mismatch")
    if not all(math.isfinite(float(v)) for v in means + scales) or any(float(v) <= 0 for v in scales):
        raise ValueError("invalid feature normalization parameters")
    calibrator.feature_means = list(map(float, means))
    calibrator.feature_scales = list(map(float, scales))
    selector = SplitConformalSelector(payload["conformal_alpha"])
    selector.threshold = float(payload["conformal_threshold"])
    association = {key: float(value) for key, value in payload["association"].items()}
    return calibrator, selector, association
