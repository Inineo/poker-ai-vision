import logging
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QApplication, QLabel, QMainWindow, QMessageBox

from camera.capture import CameraCapture, CameraError
from config import load_config
from vision.card_detector import ContourCardDetector, YoloCardDetector
from vision.perspective import warp_card
from vision.recognizer import YoloCardRecognizer
from vision.tracker import CardTracker

_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def _setup_logging() -> logging.Logger:
    Path("logs").mkdir(exist_ok=True)
    logging.basicConfig(
        filename="logs/poker_vision.log",
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    return logging.getLogger("poker_vision")


_LOGGER = _setup_logging()


def _auto_adjust_lighting(frame: np.ndarray) -> np.ndarray:
    """Normalize uneven/dim lighting using CLAHE on the L-channel."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = _CLAHE.apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


class CameraWindow(QMainWindow):
    """Minimal M0 desktop shell displaying a live camera feed."""

    def __init__(self, camera_index: int | None = None) -> None:
        super().__init__()
        self._cfg = load_config()
        if camera_index is None:
            camera_index = int(self._cfg["camera_index"])
        self.setWindowTitle("Poker Vision AI")
        self.resize(960, 540)

        self._label = QLabel("Membuka kamera...")
        self._label.setAlignment(Qt.AlignCenter)
        self._label.setStyleSheet("background-color: #111; color: #eee;")
        self.setCentralWidget(self._label)

        self._camera_index = camera_index
        self._camera: CameraCapture | None = None
        det_weights = Path(self._cfg["detector_weights"])
        det_conf = float(self._cfg["detector_conf"])
        self._detector = (
            YoloCardDetector(str(det_weights), conf=det_conf)
            if det_weights.exists()
            else ContourCardDetector()
        )
        self._fallback_detector = ContourCardDetector(min_area=5000, max_area=120000)
        self._conf_threshold = det_conf
        cards_52 = Path(self._cfg["labeler_weights"])
        self._card_labeler = (
            YoloCardDetector(str(cards_52), conf=float(self._cfg["labeler_conf"]))
            if cards_52.exists()
            else None
        )
        rec_weights = Path(self._cfg["recognizer_weights"])
        self._recognizer = YoloCardRecognizer(str(rec_weights)) if rec_weights.exists() else None
        self._tracker = CardTracker()
        self._frame_count = 0
        self._last_corner_labels = []
        self._last_time = time.perf_counter()
        self._fps = 0.0

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._update_frame)

        try:
            self._camera = CameraCapture(
                camera_index,
                width=int(self._cfg["width"]),
                height=int(self._cfg["height"]),
            )
            _LOGGER.info("Camera opened (source=%s)", camera_index)
        except CameraError as exc:
            _LOGGER.error("Camera open failed: %s", exc)
            QMessageBox.critical(self, "Camera Error", str(exc))
            self._label.setText(str(exc))
            return

        self._timer.start(int(self._cfg["timer_ms"]))

    def _update_frame(self) -> None:
        if self._camera is None:
            return

        try:
            frame = self._camera.read()
        except CameraError as exc:
            self._timer.stop()
            _LOGGER.error("Camera read failed: %s", exc)
            QMessageBox.critical(self, "Camera Error", str(exc))
            self._label.setText(str(exc))
            return

        now = time.perf_counter()
        dt = now - self._last_time
        self._last_time = now
        if dt > 0:
            self._fps = 0.9 * self._fps + 0.1 * (1.0 / dt) if self._fps > 0 else 1.0 / dt

        proc_frame = _auto_adjust_lighting(frame)
        gray = cv2.cvtColor(proc_frame, cv2.COLOR_BGR2GRAY)
        detections = [
            d
            for d in self._detector.detect(proc_frame)
            if d.confidence >= self._conf_threshold
            and float(
                np.mean(
                    gray[max(0, d.bbox[1]) : max(1, d.bbox[3]), max(0, d.bbox[0]) : max(1, d.bbox[2])]
                )
            )
            >= 100.0
        ]
        if not detections:
            detections = [
                d for d in self._fallback_detector.detect(proc_frame) if d.confidence >= 0.5
            ]
        self._frame_count += 1
        if self._frame_count % 100 == 0:
            _LOGGER.info("Perf: %.1f FPS | detected=%d", self._fps, len(detections))
        if self._card_labeler is not None and detections:
            if self._frame_count % 2 == 1 or not self._last_corner_labels:
                self._last_corner_labels = self._card_labeler.detect(proc_frame)
            corner_labels = self._last_corner_labels
        else:
            corner_labels = []

        observations: list[tuple[tuple[int, int, int, int], str, float]] = []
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
                observations.append((det.bbox, best.label or "UNCERTAIN", best.confidence))
            elif self._recognizer is not None and crop.size > 0:
                pred = self._recognizer.recognize(crop)
                observations.append((det.bbox, pred.label, pred.confidence))
            else:
                observations.append((det.bbox, "UNCERTAIN", 0.0))

        tracks = self._tracker.update(observations)
        for tr in tracks:
            label_text = (
                f"#{tr.track_id} {tr.label} ({tr.confidence:.2f})"
                if tr.label != "UNCERTAIN"
                else f"#{tr.track_id} UNCERTAIN"
            )
            tx, ty = tr.bbox[0], max(20, tr.bbox[1] - 8)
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

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_C:
            for offset in range(1, 5):
                next_idx = (self._camera_index + offset) % 5
                try:
                    new_cam = CameraCapture(
                        next_idx,
                        width=int(self._cfg["width"]),
                        height=int(self._cfg["height"]),
                    )
                except CameraError:
                    continue
                if self._camera is not None:
                    self._camera.release()
                self._camera = new_cam
                self._camera_index = next_idx
                return
            QMessageBox.warning(self, "Camera Switch", "Tidak ada kamera lain yang tersedia (index 0-4).")
        elif event.key() == Qt.Key_F:
            if self.isFullScreen():
                self.showNormal()
            else:
                self.showFullScreen()
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:
        self._timer.stop()
        if self._camera is not None:
            self._camera.release()
            self._camera = None
        _LOGGER.info("Application closed cleanly")
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    window = CameraWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
