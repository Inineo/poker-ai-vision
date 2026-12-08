from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QApplication, QLabel, QMainWindow, QMessageBox

from camera.capture import CameraCapture, CameraError
from vision.card_detector import ContourCardDetector, YoloCardDetector
from vision.perspective import warp_card
from vision.recognizer import YoloCardRecognizer


class CameraWindow(QMainWindow):
    """Minimal M0 desktop shell displaying a live camera feed."""

    def __init__(self, camera_index: int = 0) -> None:
        super().__init__()
        self.setWindowTitle("Poker Vision AI — M0 Preview")
        self.resize(960, 540)

        self._label = QLabel("Membuka kamera...")
        self._label.setAlignment(Qt.AlignCenter)
        self._label.setStyleSheet("background-color: #111; color: #eee;")
        self.setCentralWidget(self._label)

        self._camera: CameraCapture | None = None
        det_weights = Path("models/card_detector.pt")
        self._detector = (
            YoloCardDetector(str(det_weights), conf=0.5)
            if det_weights.exists()
            else ContourCardDetector()
        )
        self._conf_threshold = 0.5
        cards_52 = Path("models/cards_52.pt")
        self._card_labeler = YoloCardDetector(str(cards_52), conf=0.5) if cards_52.exists() else None
        rec_weights = Path("models/card_recognizer.pt")
        self._recognizer = YoloCardRecognizer(str(rec_weights)) if rec_weights.exists() else None
        self._last_time = time.perf_counter()
        self._fps = 0.0

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._update_frame)

        try:
            self._camera = CameraCapture(camera_index)
        except CameraError as exc:
            QMessageBox.critical(self, "Camera Error", str(exc))
            self._label.setText(str(exc))
            return

        self._timer.start(16)

    def _update_frame(self) -> None:
        if self._camera is None:
            return

        try:
            frame = self._camera.read()
        except CameraError as exc:
            self._timer.stop()
            QMessageBox.critical(self, "Camera Error", str(exc))
            self._label.setText(str(exc))
            return

        now = time.perf_counter()
        dt = now - self._last_time
        self._last_time = now
        if dt > 0:
            self._fps = 0.9 * self._fps + 0.1 * (1.0 / dt) if self._fps > 0 else 1.0 / dt

        detections = [
            d for d in self._detector.detect(frame) if d.confidence >= self._conf_threshold
        ]
        corner_labels = (
            self._card_labeler.detect(frame) if self._card_labeler is not None and detections else []
        )

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            if det.corners and len(det.corners) == 4:
                pts = np.array(det.corners, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 255), thickness=2)
                crop = warp_card(frame, det.corners)
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]

            matched = [
                c
                for c in corner_labels
                if x1 <= (c.bbox[0] + c.bbox[2]) // 2 <= x2
                and y1 <= (c.bbox[1] + c.bbox[3]) // 2 <= y2
            ]
            if matched:
                best = max(matched, key=lambda s: s.confidence)
                label_text = f"{best.label} ({best.confidence:.2f})"
            elif self._recognizer is not None and crop.size > 0:
                pred = self._recognizer.recognize(crop)
                label_text = f"{pred.label} ({pred.confidence:.2f})"
            else:
                label_text = "UNCERTAIN"

            tx, ty = det.bbox[0], max(20, det.bbox[1] - 8)
            cv2.putText(
                frame,
                label_text,
                (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

        status = f"DETECTED: {len(detections)}" if detections else "SCANNING"
        cv2.putText(
            frame,
            f"LIVE | {self._fps:.1f} FPS | {status}",
            (16, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        image = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(image).scaled(
            self._label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self._label.setPixmap(pixmap)

    def closeEvent(self, event) -> None:
        self._timer.stop()
        if self._camera is not None:
            self._camera.release()
            self._camera = None
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    window = CameraWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
