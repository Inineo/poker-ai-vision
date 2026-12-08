import cv2
import numpy as np

from vision.detector import CardDetection


class ContourCardDetector:
    """Baseline OpenCV contour/polygon card detector (no ML weights required)."""

    def __init__(self, min_area: int = 8000, approx_eps: float = 0.02) -> None:
        self.min_area = min_area
        self.approx_eps = approx_eps

    def detect(self, frame) -> list[CardDetection]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[CardDetection] = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area:
                continue

            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, self.approx_eps * peri, True)
            if len(approx) != 4:
                continue

            x, y, w, h = cv2.boundingRect(approx)
            corners = [(int(pt[0][0]), int(pt[0][1])) for pt in approx]
            # Heuristic confidence based on area ratio vs bounding rect
            rect_area = max(w * h, 1)
            confidence = min(1.0, float(area / rect_area))
            detections.append(
                CardDetection(
                    bbox=(x, y, x + w, y + h),
                    confidence=confidence,
                    corners=corners,
                )
            )

        return detections
