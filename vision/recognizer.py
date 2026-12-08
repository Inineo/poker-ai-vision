from dataclasses import dataclass
from typing import Protocol

RANKS = ("2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A")
SUITS = ("S", "H", "D", "C")
CARD_CLASSES = tuple(f"{r}{s}" for r in RANKS for s in SUITS)


@dataclass(frozen=True)
class CardPrediction:
    """Rank/suit recognition result for a normalized card crop."""

    label: str  # e.g. "AS" or "UNCERTAIN"
    confidence: float
    rank: str | None = None
    suit: str | None = None


class CardRecognizer(Protocol):
    """Interface for card rank/suit classifiers."""

    def recognize(self, card_crop) -> CardPrediction:
        """Predict rank and suit from an upright card crop."""
        ...


class YoloCardRecognizer:
    """YOLO-based 52-class card recognizer with UNCERTAIN fallback."""

    def __init__(
        self,
        weights_path: str = "models/card_recognizer.pt",
        conf_threshold: float = 0.6,
    ) -> None:
        from ultralytics import YOLO

        self._model = YOLO(weights_path)
        self.conf_threshold = conf_threshold

    def recognize(self, card_crop) -> CardPrediction:
        results = self._model.predict(card_crop, verbose=False)
        if not results or results[0].probs is None:
            return CardPrediction(label="UNCERTAIN", confidence=0.0)

        probs = results[0].probs
        conf = float(probs.top1conf)
        if conf < self.conf_threshold:
            return CardPrediction(label="UNCERTAIN", confidence=conf)

        name = str(results[0].names[int(probs.top1)]).upper()
        rank = name[:-1] if len(name) >= 2 else None
        suit = name[-1] if len(name) >= 2 else None
        return CardPrediction(label=name, confidence=conf, rank=rank, suit=suit)
