"""ICVEC: Instruction-Conditioned, View-consistent Evidence Calibration.

This module is model-agnostic. A detector/segmenter adapter supplies candidate
boxes, masks, semantic scores and RGB-D geometry; an LLM adapter supplies
structured instruction checks. It deliberately does not call an LLM or move a
robot. Coordinates passed to Candidate.centroid_world must be in one shared
robot/world frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Iterable, List, Optional, Sequence, Tuple

FEATURE_NAMES = (
    "detector_logit",
    "semantic_match",
    "attribute_match",
    "relation_match",
    "view_support",
    "geometry_consistency",
    "visibility",
    "depth_quality",
    "localization_quality",
    "mask_quality",
)


def _clip(value: float, low: float, high: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("scores and probabilities must be finite")
    return max(low, min(high, value))


def _sigmoid(value: float) -> float:
    # Stable logistic function for both large positive and negative logits.
    if value >= 0.0:
        z = math.exp(-min(value, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(value, -60.0))
    return z / (1.0 + z)


def _logit(probability: float) -> float:
    p = _clip(probability, 1e-5, 1.0 - 1e-5)
    return math.log(p / (1.0 - p))


def _distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def _normalized_embedding(values: Optional[Sequence[float]]) -> Optional[Tuple[float, ...]]:
    if values is None or not values:
        return None
    vector = tuple(float(v) for v in values)
    if not all(math.isfinite(v) for v in vector):
        return None
    norm = math.sqrt(sum(v * v for v in vector))
    if norm <= 1e-12:
        return None
    return tuple(v / norm for v in vector)


def _cosine_distance(a: Optional[Sequence[float]], b: Optional[Sequence[float]]) -> Optional[float]:
    if a is None or b is None or len(a) != len(b):
        return None
    na, nb = _normalized_embedding(a), _normalized_embedding(b)
    if na is None or nb is None:
        return None
    return _clip(1.0 - sum(x * y for x, y in zip(na, nb)), 0.0, 2.0)


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        raise ValueError("median of empty values")
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


Matrix3 = Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]


def _mat_add(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Matrix3:
    return tuple(tuple(float(a[i][j]) + float(b[i][j]) for j in range(3))
                 for i in range(3))  # type: ignore[return-value]


def _mat_vec(a: Sequence[Sequence[float]], x: Sequence[float]) -> Tuple[float, float, float]:
    return tuple(sum(float(a[i][j]) * float(x[j]) for j in range(3))
                 for i in range(3))  # type: ignore[return-value]


def _inverse3(a: Sequence[Sequence[float]]) -> Matrix3:
    """Invert a regularized 3x3 covariance matrix without external libraries."""
    m = [[float(a[i][j]) + (1e-9 if i == j else 0.0) for j in range(3)] for i in range(3)]
    det = (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
           - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
           + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
    if not math.isfinite(det) or abs(det) < 1e-18:
        diag = [max(1e-6, abs(m[i][i])) for i in range(3)]
        return ((1.0 / diag[0], 0.0, 0.0),
                (0.0, 1.0 / diag[1], 0.0),
                (0.0, 0.0, 1.0 / diag[2]))
    cof = (
        (m[1][1] * m[2][2] - m[1][2] * m[2][1], m[0][2] * m[2][1] - m[0][1] * m[2][2], m[0][1] * m[1][2] - m[0][2] * m[1][1]),
        (m[1][2] * m[2][0] - m[1][0] * m[2][2], m[0][0] * m[2][2] - m[0][2] * m[2][0], m[0][2] * m[1][0] - m[0][0] * m[1][2]),
        (m[1][0] * m[2][1] - m[1][1] * m[2][0], m[0][1] * m[2][0] - m[0][0] * m[2][1], m[0][0] * m[1][1] - m[0][1] * m[1][0]),
    )
    return tuple(tuple(cof[i][j] / det for j in range(3))
                 for i in range(3))  # type: ignore[return-value]


def _candidate_covariance(candidate: "Candidate") -> Matrix3:
    if candidate.centroid_covariance_m2 is not None:
        raw = candidate.centroid_covariance_m2
        sym = [[0.5 * (float(raw[i][j]) + float(raw[j][i])) for j in range(3)]
               for i in range(3)]
        if all(math.isfinite(v) for row in sym for v in row):
            jitter = 1e-9
            for _ in range(8):
                a00, a11, a22 = sym[0][0] + jitter, sym[1][1] + jitter, sym[2][2] + jitter
                if a00 > 0.0:
                    l00 = math.sqrt(a00)
                    l10, l20 = sym[1][0] / l00, sym[2][0] / l00
                    d11 = a11 - l10 * l10
                    if d11 > 0.0:
                        l11 = math.sqrt(d11)
                        l21 = (sym[2][1] - l20 * l10) / l11
                        d22 = a22 - l20 * l20 - l21 * l21
                        if d22 > 0.0:
                            return tuple(tuple(sym[i][j] + (jitter if i == j else 0.0)
                                               for j in range(3))
                                         for i in range(3))  # type: ignore[return-value]
                jitter *= 10.0
        # Invalid or indefinite user covariance: fail closed to a conservative
        # diagonal covariance rather than letting it create negative distances.
        diag = [max(1e-6, abs(float(raw[i][i])) if math.isfinite(float(raw[i][i])) else 0.0)
                for i in range(3)]
        return ((diag[0], 0.0, 0.0), (0.0, diag[1], 0.0), (0.0, 0.0, diag[2]))
    # Fallback prior only; production adapters should estimate depth and
    # hand-eye calibration uncertainty from sensor data.
    sigma = 0.008 + 0.04 * (1.0 - candidate.depth_quality)
    variance = sigma * sigma
    return ((variance, 0.0, 0.0), (0.0, variance, 0.0), (0.0, 0.0, variance))


def _mahalanobis2(a: Sequence[float], b: Sequence[float],
                  covariance: Sequence[Sequence[float]]) -> float:
    delta = [float(a[i]) - float(b[i]) for i in range(3)]
    transformed = _mat_vec(_inverse3(covariance), delta)
    return max(0.0, sum(delta[i] * transformed[i] for i in range(3)))


def _hungarian(cost: Sequence[Sequence[float]]) -> List[int]:
    """Minimum-cost square assignment; returns a column for each row."""
    n = len(cost)
    if n == 0:
        return []
    if any(len(row) != n for row in cost):
        raise ValueError("Hungarian solver requires a square cost matrix")
    u, v = [0.0] * (n + 1), [0.0] * (n + 1)
    p, way = [0] * (n + 1), [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta, j1 = float("inf"), 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = float(cost[i0 - 1][j - 1]) - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    assignment = [-1] * n
    for j in range(1, n + 1):
        if p[j] != 0:
            assignment[p[j] - 1] = j - 1
    return assignment


@dataclass(frozen=True)
class Candidate:
    """One detector/segmenter hypothesis from one camera view.

    Instruction and quality scores come from calibrated visual modules or
    deterministic verifiers. Keep scores in [0, 1]; do not pass free-form LLM
    confidence without calibration. Quality scores at inference must be
    predictions, not ground-truth IoU. Appearance embeddings should come from
    an encoder comparable across camera views.
    """

    view_id: str
    class_name: str
    bbox_xyxy: Tuple[float, float, float, float]
    detector_score: float
    semantic_match: float = 0.5
    attribute_match: float = 0.5
    relation_match: float = 0.5
    visibility: float = 1.0
    depth_quality: float = 0.0
    centroid_world: Optional[Tuple[float, float, float]] = None
    # Covariance of centroid_world in m^2 in the shared world frame.
    centroid_covariance_m2: Optional[Tuple[Tuple[float, float, float], ...]] = None
    appearance_embedding: Optional[Tuple[float, ...]] = None
    localization_quality: float = 0.5
    mask_quality: float = 0.5
    metadata: dict = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        for name in (
            "detector_score",
            "semantic_match",
            "attribute_match",
            "relation_match",
            "visibility",
            "depth_quality",
            "localization_quality",
            "mask_quality",
        ):
            object.__setattr__(self, name, _clip(getattr(self, name), 0.0, 1.0))
        if len(self.bbox_xyxy) != 4:
            raise ValueError("bbox_xyxy must contain x1, y1, x2, y2")
        box = tuple(float(v) for v in self.bbox_xyxy)
        if not all(math.isfinite(v) for v in box) or box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError("bbox_xyxy must be a finite box with positive area")
        object.__setattr__(self, "bbox_xyxy", box)
        if not self.view_id or not self.class_name:
            raise ValueError("view_id and canonical class_name must be non-empty")
        if self.centroid_world is not None and len(self.centroid_world) != 3:
            raise ValueError("centroid_world must be an (x, y, z) tuple")
        if self.centroid_world is not None:
            center = tuple(float(v) for v in self.centroid_world)
            if not all(math.isfinite(v) for v in center):
                raise ValueError("centroid_world must be finite")
            object.__setattr__(self, "centroid_world", center)
        if self.appearance_embedding is not None:
            embedding = _normalized_embedding(self.appearance_embedding)
            if embedding is None:
                raise ValueError("appearance_embedding must be a finite non-zero vector")
            object.__setattr__(self, "appearance_embedding", embedding)
        if self.centroid_covariance_m2 is not None:
            if len(self.centroid_covariance_m2) != 3 or any(len(row) != 3 for row in self.centroid_covariance_m2):
                raise ValueError("centroid_covariance_m2 must be 3x3")


@dataclass
class InstanceHypothesis:
    """Cross-view observations believed to describe one physical instance."""

    members: List[Candidate]
    centroid_world: Optional[Tuple[float, float, float]]
    centroid_covariance_m2: Optional[Matrix3]
    view_support: float
    geometry_consistency: float
    probability: float = 0.0
    feature_vector: Tuple[float, ...] = ()

    @property
    def class_name(self) -> str:
        return self.members[0].class_name


class Calibrator:
    """Small logistic evidence calibrator trained on held-out labeled data.

    Training examples are (feature_vector, is_instruction_target). Fit only on
    the training split; choose the operating threshold on a separate
    validation split. The default weights are a transparent cold-start prior,
    not a claim of measured performance.
    """

    def __init__(self, weights: Optional[Sequence[float]] = None,
                 bias: float = -1.0, temperature: float = 1.0) -> None:
        self.weights = list(weights) if weights is not None else [
            0.80, 1.00, 0.80, 0.60, 0.70, 0.80, 0.10, 0.25, 0.45, 0.35
        ]
        if len(self.weights) != len(FEATURE_NAMES):
            raise ValueError("weight count must match FEATURE_NAMES")
        self.bias = float(bias)
        self.temperature = max(0.05, float(temperature))
        self.feature_means = [0.0] * len(self.weights)
        self.feature_scales = [1.0] * len(self.weights)

    def _transformed(self, features: Sequence[float]) -> List[float]:
        if len(features) != len(self.weights):
            raise ValueError("feature count must match FEATURE_NAMES")
        return [(float(x) - mean) / scale
                for x, mean, scale in zip(features, self.feature_means, self.feature_scales)]

    def _raw_logit(self, features: Sequence[float]) -> float:
        transformed = self._transformed(features)
        return self.bias + sum(w * x for w, x in zip(self.weights, transformed))

    def probability(self, features: Sequence[float]) -> float:
        return _sigmoid(self._raw_logit(features) / self.temperature)

    def fit(self, examples: Sequence[Tuple[Sequence[float], int]],
            epochs: int = 800, learning_rate: float = 0.025,
            l2: float = 1e-3) -> "Calibrator":
        """Fit weights with deterministic full-batch gradient descent.

        Requires both positive and negative labeled examples. Use balanced or
        deployment-representative sampling; otherwise the intercept is biased.
        """
        if len(examples) < 2:
            raise ValueError("at least two labeled examples are required")
        xs_raw = [list(map(float, x)) for x, _ in examples]
        if any(y not in (0, 1) for _, y in examples):
            raise ValueError("calibration labels must be binary 0/1")
        ys = [int(y) for _, y in examples]
        if any(len(x) != len(self.weights) for x in xs_raw):
            raise ValueError("feature count must match FEATURE_NAMES")
        if any(not math.isfinite(value) for row in xs_raw for value in row):
            raise ValueError("calibration features must be finite")
        if set(ys) != {0, 1}:
            raise ValueError("calibration data must contain positive and negative labels")
        if learning_rate <= 0.0 or l2 < 0.0:
            raise ValueError("learning_rate must be positive and l2 non-negative")

        n = float(len(examples))
        self.feature_means = [sum(row[j] for row in xs_raw) / n
                              for j in range(len(self.weights))]
        variances = [sum((row[j] - self.feature_means[j]) ** 2 for row in xs_raw) / n
                     for j in range(len(self.weights))]
        self.feature_scales = [max(1e-6, math.sqrt(value)) for value in variances]
        xs = [[(row[j] - self.feature_means[j]) / self.feature_scales[j]
               for j in range(len(self.weights))] for row in xs_raw]
        # Standardization makes optimization stable across logits and [0,1] features.
        weights = [0.0] * len(self.weights)
        bias = 0.0
        for _ in range(max(1, int(epochs))):
            grad_w = [0.0] * len(weights)
            grad_b = 0.0
            for x, y in zip(xs, ys):
                p = _sigmoid(bias + sum(w * xi for w, xi in zip(weights, x)))
                error = p - y
                grad_b += error
                for i, xi in enumerate(x):
                    grad_w[i] += error * xi
            bias -= learning_rate * grad_b / n
            for i in range(len(weights)):
                weights[i] -= learning_rate * (grad_w[i] / n + l2 * weights[i])
        self.weights = weights
        self.bias = bias
        return self

    def fit_temperature(
        self,
        calibration_examples: Sequence[Tuple[Sequence[float], int]],
        min_temperature: float = 0.25,
        max_temperature: float = 4.0,
        iterations: int = 80,
    ) -> "Calibrator":
        """Fit scalar temperature on a disjoint calibration split by NLL."""
        if not calibration_examples:
            raise ValueError("temperature calibration examples are required")
        if any(y not in (0, 1) for _, y in calibration_examples):
            raise ValueError("temperature calibration labels must be binary 0/1")
        rows = [(list(map(float, x)), int(y)) for x, y in calibration_examples]
        if any(len(x) != len(self.weights) or
               any(not math.isfinite(v) for v in x) for x, _ in rows):
            raise ValueError("invalid calibration feature vector or label")
        if {y for _, y in rows} != {0, 1}:
            raise ValueError("temperature split must contain positive and negative labels")
        if min_temperature <= 0.0 or max_temperature <= min_temperature:
            raise ValueError("temperature bounds must be positive and increasing")

        logits = [self._raw_logit(x) for x, _ in rows]
        labels = [y for _, y in rows]

        def nll(temperature: float) -> float:
            loss = 0.0
            for logit, label in zip(logits, labels):
                p = _clip(_sigmoid(logit / temperature), 1e-12, 1.0 - 1e-12)
                loss -= label * math.log(p) + (1 - label) * math.log(1.0 - p)
            return loss / len(rows)

        # Golden-section search is deterministic and needs no numerical package.
        left, right = float(min_temperature), float(max_temperature)
        ratio = (math.sqrt(5.0) - 1.0) / 2.0
        c = right - ratio * (right - left)
        d = left + ratio * (right - left)
        for _ in range(max(1, int(iterations))):
            if nll(c) <= nll(d):
                right, d = d, c
                c = right - ratio * (right - left)
            else:
                left, c = c, d
                d = left + ratio * (right - left)
        self.temperature = 0.5 * (left + right)
        return self


def masked_depth_to_world_points(
    mask: Sequence[Sequence[bool]],
    depth_m: Sequence[Sequence[float]],
    intrinsics: Tuple[float, float, float, float],
    camera_to_world: Sequence[Sequence[float]],
    stride: int = 3,
    min_depth_m: float = 0.05,
    max_depth_m: float = 5.0,
) -> List[Tuple[float, float, float]]:
    """Back-project masked RGB-D pixels and transform them to world frame.

    intrinsics = (fx, fy, cx, cy); camera_to_world is a 4x4 homogeneous
    transform. The returned points can be robustly summarized for instance
    matching. Input arrays must have equal dimensions and depth must be meters.
    """
    if len(mask) != len(depth_m) or any(len(a) != len(b) for a, b in zip(mask, depth_m)):
        raise ValueError("mask and depth image dimensions must match")
    if len(camera_to_world) != 4 or any(len(row) != 4 for row in camera_to_world):
        raise ValueError("camera_to_world must be 4x4")
    fx, fy, cx, cy = map(float, intrinsics)
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError("focal lengths must be positive")
    step = max(1, int(stride))
    points: List[Tuple[float, float, float]] = []
    for v in range(0, len(mask), step):
        for u in range(0, len(mask[v]), step):
            z = float(depth_m[v][u])
            if not mask[v][u] or not math.isfinite(z) or not min_depth_m <= z <= max_depth_m:
                continue
            x = (u - cx) * z / fx
            y = (v - cy) * z / fy
            p = (x, y, z, 1.0)
            q = [sum(float(camera_to_world[r][c]) * p[c] for c in range(4)) for r in range(4)]
            if abs(q[3]) > 1e-9:
                points.append((q[0] / q[3], q[1] / q[3], q[2] / q[3]))
    return points


def robust_centroid(points: Sequence[Sequence[float]]) -> Optional[Tuple[float, float, float]]:
    """Coordinate-wise median, resistant to depth-edge outliers."""
    valid = [p for p in points if len(p) == 3 and all(math.isfinite(float(x)) for x in p)]
    if not valid:
        return None
    return tuple(_median([float(p[i]) for p in valid]) for i in range(3))  # type: ignore[return-value]


def fuse_instances(
    candidates: Iterable[Candidate],
    total_views: Optional[int] = None,
    association_gate_chi2: float = 11.34,
    calibration_sigma_m: float = 0.003,
    max_association_distance_m: float = 0.10,
    appearance_weight: float = 2.0,
) -> List[InstanceHypothesis]:
    """Associate each view to tracks with covariance-aware global assignment.

    Mahalanobis distance accounts for per-observation depth uncertainty and
    camera calibration uncertainty. Hungarian assignment prevents two
    detections from one view being attached to the same physical instance.
    Observations without 3D geometry remain single-view hypotheses.
    """
    gate = max(1e-3, float(association_gate_chi2))
    max_distance = max(1e-4, float(max_association_distance_m))
    cal_var = max(0.0, float(calibration_sigma_m)) ** 2
    cal_cov: Matrix3 = ((cal_var, 0.0, 0.0), (0.0, cal_var, 0.0), (0.0, 0.0, cal_var))
    ordered = list(candidates)
    views = sorted({c.view_id for c in ordered})
    view_count = max(1, total_views if total_views is not None else len(views))
    by_view = {view: [c for c in ordered if c.view_id == view] for view in views}
    # Seed from the view with the most 3D candidates to reduce track birth bias.
    views.sort(key=lambda view: sum(c.centroid_world is not None for c in by_view[view]), reverse=True)
    tracks: List[dict] = []
    geometryless: List[Candidate] = []

    def add_track(candidate: Candidate) -> None:
        tracks.append({"members": [candidate], "center": candidate.centroid_world,
                       "measurement_cov": _candidate_covariance(candidate),
                       "embedding": _normalized_embedding(candidate.appearance_embedding)})

    for view_index, view in enumerate(views):
        current = by_view[view]
        geometric = [c for c in current if c.centroid_world is not None]
        geometryless.extend(c for c in current if c.centroid_world is None)
        if view_index == 0 or not tracks:
            for candidate in geometric:
                add_track(candidate)
            continue
        n, m = len(tracks), len(geometric)
        if m == 0:
            continue
        # Augmented square matrix: unmatched track and new candidate each pay
        # half the gate, so a match is selected only when its joint cost is lower.
        size = n + m
        unmatched_cost = gate * 0.5
        forbidden = 1e6
        costs = [[0.0] * size for _ in range(size)]
        for i, track in enumerate(tracks):
            for j, candidate in enumerate(geometric):
                if track["members"][0].class_name.casefold() != candidate.class_name.casefold():
                    costs[i][j] = forbidden
                    continue
                if track["center"] is None:
                    costs[i][j] = forbidden
                    continue
                covariance = _mat_add(track["measurement_cov"], _candidate_covariance(candidate))
                covariance = _mat_add(covariance, cal_cov)
                d2 = _mahalanobis2(track["center"], candidate.centroid_world, covariance)
                # Keep an absolute physical gate as protection against diffuse
                # covariance making a distant distractor look statistically close.
                if d2 > gate or _distance(track["center"], candidate.centroid_world) > max_distance:
                    costs[i][j] = forbidden
                else:
                    members = track["members"]
                    attr_med = _median([x.attribute_match for x in members])
                    rel_med = _median([x.relation_match for x in members])
                    appearance = _cosine_distance(track["embedding"], candidate.appearance_embedding)
                    appearance_cost = 0.0 if appearance is None else appearance_weight * appearance
                    # Soft semantic and appearance evidence breaks geometric ties.
                    costs[i][j] = d2 + 1.5 * abs(attr_med - candidate.attribute_match) \
                        + 0.75 * abs(rel_med - candidate.relation_match) + appearance_cost
            for j in range(m, size):
                costs[i][j] = unmatched_cost
        for i in range(n, size):
            for j in range(m):
                costs[i][j] = unmatched_cost
            for j in range(m, size):
                costs[i][j] = 0.0

        assignment = _hungarian(costs)
        matched_candidates = set()
        for i in range(n):
            j = assignment[i]
            if j < 0 or j >= m or costs[i][j] >= 2.0 * unmatched_cost:
                continue
            candidate = geometric[j]
            tracks[i]["members"].append(candidate)
            old_cov = tracks[i]["measurement_cov"]
            obs_cov = _candidate_covariance(candidate)
            old_precision, obs_precision = _inverse3(old_cov), _inverse3(obs_cov)
            fused_cov = _inverse3(_mat_add(old_precision, obs_precision))
            old_info = _mat_vec(old_precision, tracks[i]["center"])
            obs_info = _mat_vec(obs_precision, candidate.centroid_world)
            info = tuple(old_info[k] + obs_info[k] for k in range(3))
            tracks[i]["center"] = _mat_vec(fused_cov, info)
            tracks[i]["measurement_cov"] = fused_cov
            old_embedding = tracks[i]["embedding"]
            new_embedding = _normalized_embedding(candidate.appearance_embedding)
            if old_embedding is None:
                tracks[i]["embedding"] = new_embedding
            elif new_embedding is not None and len(old_embedding) == len(new_embedding):
                tracks[i]["embedding"] = _normalized_embedding(
                    tuple(a + b for a, b in zip(old_embedding, new_embedding)))
            matched_candidates.add(j)
        for j, candidate in enumerate(geometric):
            if j not in matched_candidates:
                add_track(candidate)

    track_groups = [track["members"] for track in tracks] + [[c] for c in geometryless]
    hypotheses: List[InstanceHypothesis] = []
    for group in track_groups:
        centers = [c.centroid_world for c in group if c.centroid_world is not None]
        median_center = robust_centroid(centers)
        # Use the precision-weighted track center/covariance when available.
        track = next((t for t in tracks if t["members"] is group), None)
        center = track["center"] if track else median_center
        measurement_cov = (track["measurement_cov"] if track
                           else (_candidate_covariance(group[0]) if center else None))
        # Calibration/alignment uncertainty is a shared floor and must not
        # shrink away as more views are fused.
        covariance = _mat_add(measurement_cov, cal_cov) if measurement_cov else None
        if len(group) < 2 or center is None:
            consistency = 0.0
        else:
            residuals = []
            for candidate in group:
                total_cov = _mat_add(_candidate_covariance(candidate), covariance)
                residuals.append(math.sqrt(_mahalanobis2(center, candidate.centroid_world, total_cov)))
            consistency = math.exp(-sum(residuals) / (len(residuals) * math.sqrt(3.0)))
        support = min(1.0, len({c.view_id for c in group}) / float(view_count))
        hypotheses.append(InstanceHypothesis(group, center, covariance, support, consistency))
    return hypotheses


def _features(hypothesis: InstanceHypothesis) -> Tuple[float, ...]:
    # Aggregating instruction and detector evidence with the median prevents a
    # single overconfident view from dominating the cross-view decision.
    members = hypothesis.members
    med = lambda name: _median([getattr(c, name) for c in members])
    detector = _clip(med("detector_score"), 1e-5, 1.0 - 1e-5)
    return (
        _clip(_logit(detector), -5.0, 5.0),
        med("semantic_match"),
        med("attribute_match"),
        med("relation_match"),
        hypothesis.view_support,
        hypothesis.geometry_consistency,
        med("visibility"),
        med("depth_quality"),
        med("localization_quality"),
        med("mask_quality"),
    )


def rank_instances(
    candidates: Iterable[Candidate],
    calibrator: Optional[Calibrator] = None,
    total_views: Optional[int] = None,
    association_gate_chi2: float = 11.34,
    calibration_sigma_m: float = 0.003,
    max_association_distance_m: float = 0.10,
    appearance_weight: float = 2.0,
) -> List[InstanceHypothesis]:
    """Fuse, score, and rank hypotheses; highest calibrated probability first."""
    model = calibrator or Calibrator()
    hypotheses = fuse_instances(candidates, total_views, association_gate_chi2,
                                calibration_sigma_m, max_association_distance_m,
                                appearance_weight)
    for hypothesis in hypotheses:
        hypothesis.feature_vector = _features(hypothesis)
        hypothesis.probability = model.probability(hypothesis.feature_vector)
    return sorted(hypotheses, key=lambda h: h.probability, reverse=True)


def select_singleton(
    ranked_hypotheses: Sequence[InstanceHypothesis],
    selector: "SplitConformalSelector",
) -> Tuple[Optional[InstanceHypothesis], "ConformalDecision"]:
    """Apply conformal set prediction; return a target only for a singleton."""
    decision = selector.predict([h.probability for h in ranked_hypotheses])
    selected = (ranked_hypotheses[decision.selected_index]
                if decision.selected_index is not None else None)
    return selected, decision


def calibration_threshold(
    labeled_probabilities: Sequence[Tuple[float, int]],
    target_precision: float = 0.95,
    min_predictions: int = 10,
) -> float:
    """Choose the least restrictive threshold meeting validation precision.

    Returns 1.0 if the validation set cannot meet the requested precision.
    This is an operating-point selection, not a statistical guarantee; report
    a confidence interval and evaluate once on a held-out test set.
    """
    target = _clip(target_precision, 0.0, 1.0)
    if not labeled_probabilities:
        raise ValueError("validation probabilities are required")
    candidates = sorted({float(p) for p, _ in labeled_probabilities}, reverse=True)
    best = 1.0
    for threshold in reversed(candidates):
        selected = [int(y) for p, y in labeled_probabilities if float(p) >= threshold]
        if len(selected) >= max(1, int(min_predictions)):
            precision = sum(selected) / float(len(selected))
            if precision >= target:
                best = threshold
                break
    return best


@dataclass(frozen=True)
class ConformalDecision:
    """Set-valued result; selected_index is None when the system abstains."""

    prediction_set: Tuple[int, ...]
    selected_index: Optional[int]
    nonconformity_threshold: float


class SplitConformalSelector:
    """Split-conformal singleton selector for precision-first target choice.

    Each calibration row is (candidate_probabilities, true_candidate_index).
    Use -1 when the detector missed the target; this contributes worst-case
    nonconformity. Calibration rows must be independent at the scene/task level
    and exchangeable with deployment tasks for the marginal coverage claim.
    The method does not promise conditional precision on accepted predictions.
    """

    def __init__(self, alpha: float = 0.05) -> None:
        self.alpha = _clip(alpha, 1e-6, 0.999999)
        self.threshold: Optional[float] = None

    def fit(
        self,
        calibration_examples: Sequence[Tuple[Sequence[float], int]],
    ) -> "SplitConformalSelector":
        if not calibration_examples:
            raise ValueError("scene-level calibration examples are required")
        scores = []
        for probabilities, true_index in calibration_examples:
            probs = [_clip(p, 0.0, 1.0) for p in probabilities]
            if true_index < 0 or true_index >= len(probs):
                scores.append(1.0)
            else:
                scores.append(1.0 - probs[true_index])
        ordered = sorted(scores)
        # Finite-sample split-conformal quantile: ceil((n+1)(1-alpha)).
        rank = int(math.ceil((len(ordered) + 1) * (1.0 - self.alpha)))
        self.threshold = 1.0 if rank > len(ordered) else ordered[max(0, rank - 1)]
        return self

    def predict(self, candidate_probabilities: Sequence[float]) -> ConformalDecision:
        if self.threshold is None:
            raise RuntimeError("fit the selector on a calibration split first")
        probs = [_clip(p, 0.0, 1.0) for p in candidate_probabilities]
        # With too little calibration data, q=1 yields the full set. Explicitly
        # abstain rather than mistakenly treating a one-candidate input as safe.
        if self.threshold >= 1.0 or not probs:
            return ConformalDecision(tuple(range(len(probs))), None, self.threshold)
        members = tuple(i for i, p in enumerate(probs) if 1.0 - p <= self.threshold)
        selected = members[0] if len(members) == 1 else None
        return ConformalDecision(members, selected, self.threshold)
