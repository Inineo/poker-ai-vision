from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class CardDetection:
    """Single card localization result without card identity."""

    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    corners: list[tuple[int, int]] | None = None  # 4-point polygon if supported


class CardDetector(Protocol):
    """Interface for card localization models."""

    def detect(self, frame) -> list[CardDetection]:
        """Return localized cards in a BGR frame."""
        ...
