import cv2


class CameraError(RuntimeError):
    """Raised when the camera cannot be opened or read."""


class CameraCapture:
    """Minimal OpenCV camera wrapper for M0 live preview."""

    def __init__(self, source: int | str = 0, width: int = 1280, height: int = 720) -> None:
        self.index = source
        self._cap = (
            cv2.VideoCapture(source)
            if isinstance(source, str)
            else cv2.VideoCapture(source, cv2.CAP_DSHOW)
        )
        if not self._cap.isOpened():
            self._cap.release()
            raise CameraError(f"Tidak dapat membuka kamera: {source}.")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def read(self):
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise CameraError(f"Gagal membaca frame dari kamera index {self.index}.")
        return frame

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
