import cv2


class CameraError(RuntimeError):
    """Raised when the camera cannot be opened or read."""


class CameraCapture:
    """Minimal OpenCV camera wrapper for M0 live preview."""

    def __init__(self, index: int = 0) -> None:
        self.index = index
        self._cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not self._cap.isOpened():
            self._cap.release()
            raise CameraError(f"Tidak dapat membuka kamera index {index}.")

    def read(self):
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise CameraError(f"Gagal membaca frame dari kamera index {self.index}.")
        return frame

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
