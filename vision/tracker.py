from collections import Counter, deque
from dataclasses import dataclass, field


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


@dataclass
class CardTrack:
    """Tracked card with temporary ID and smoothed label history."""

    track_id: int
    bbox: tuple[int, int, int, int]
    label: str = "UNCERTAIN"
    confidence: float = 0.0
    state: str = "NEW"  # NEW, TENTATIVE, STABLE, UNCERTAIN, LOST
    missed: int = 0
    _history: deque[tuple[str, float]] = field(default_factory=lambda: deque(maxlen=8))

    def push_observation(self, bbox: tuple[int, int, int, int], label: str, conf: float) -> None:
        self.bbox = bbox
        self.missed = 0
        self._history.append((label, conf))

        valid = [(lbl, c) for lbl, c in self._history if lbl != "UNCERTAIN"]
        if not valid:
            self.label = "UNCERTAIN"
            self.confidence = conf
            self.state = "UNCERTAIN" if len(self._history) >= 3 else "TENTATIVE"
            return

        counts = Counter(lbl for lbl, _ in valid)
        best_lbl, best_cnt = counts.most_common(1)[0]
        self.label = best_lbl
        self.confidence = max(c for lbl, c in valid if lbl == best_lbl)
        self.state = "STABLE" if best_cnt >= 3 else "TENTATIVE"


class CardTracker:
    """IoU-based multi-card tracker with temporal label smoothing."""

    def __init__(self, iou_threshold: float = 0.3, max_missed: int = 10) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self._next_id = 1
        self._tracks: list[CardTrack] = []

    def update(
        self, observations: list[tuple[tuple[int, int, int, int], str, float]]
    ) -> list[CardTrack]:
        """Match observations [(bbox, label, conf)] to existing tracks."""
        unmatched_tracks = set(range(len(self._tracks)))
        matched_obs: set[int] = set()

        for obs_idx, (bbox, label, conf) in enumerate(observations):
            best_t_idx = -1
            best_iou = self.iou_threshold
            for t_idx in unmatched_tracks:
                score = _iou(self._tracks[t_idx].bbox, bbox)
                if score > best_iou:
                    best_iou = score
                    best_t_idx = t_idx

            if best_t_idx >= 0:
                self._tracks[best_t_idx].push_observation(bbox, label, conf)
                unmatched_tracks.remove(best_t_idx)
                matched_obs.add(obs_idx)

        for obs_idx, (bbox, label, conf) in enumerate(observations):
            if obs_idx not in matched_obs:
                track = CardTrack(track_id=self._next_id, bbox=bbox)
                self._next_id += 1
                track.push_observation(bbox, label, conf)
                self._tracks.append(track)

        for t_idx in unmatched_tracks:
            self._tracks[t_idx].missed += 1
            self._tracks[t_idx].state = "LOST"

        self._tracks = [t for t in self._tracks if t.missed <= self.max_missed]
        return [t for t in self._tracks if t.missed == 0]
