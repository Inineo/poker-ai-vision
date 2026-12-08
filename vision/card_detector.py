import cv2
import numpy as np

from vision.detector import CardDetection


class ContourCardDetector:
    """Baseline OpenCV threshold + contour card detector (no ML weights required)."""

    def __init__(self, min_area: int = 2500) -> None:
        self.min_area = min_area
        self._kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    def detect(self, frame) -> list[CardDetection]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            71,
            -5,
        )
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, self._kernel)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[CardDetection] = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area:
                continue

            rect = cv2.minAreaRect(cnt)
            (_, _), (rw, rh), _ = rect
            if rw < 1 or rh < 1:
                continue

            aspect = max(rw, rh) / min(rw, rh)
            if not (1.15 <= aspect <= 1.85):
                continue

            box = cv2.boxPoints(rect)
            corners = [(int(pt[0]), int(pt[1])) for pt in box]
            x, y, w, h = cv2.boundingRect(cnt)
            rect_area = max(rw * rh, 1.0)
            confidence = min(1.0, float(area / rect_area))

            detections.append(
                CardDetection(
                    bbox=(x, y, x + w, y + h),
                    confidence=confidence,
                    corners=corners,
                )
            )

        return detections
