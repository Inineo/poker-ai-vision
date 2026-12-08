import cv2
import numpy as np


def order_corners(corners: list[tuple[int, int]]) -> np.ndarray:
    """Order 4 points as: top-left, top-right, bottom-right, bottom-left."""
    pts = np.array(corners, dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def warp_card(
    frame: np.ndarray,
    corners: list[tuple[int, int]],
    width: int = 200,
    height: int = 280,
) -> np.ndarray:
    """Warp a 4-corner card polygon into a upright normalized crop."""
    src = order_corners(corners)
    # Ensure portrait orientation if card is lying horizontally
    w_top = np.linalg.norm(src[1] - src[0])
    h_left = np.linalg.norm(src[3] - src[0])
    if w_top > h_left:
        src = np.roll(src, -1, axis=0)

    dst = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(frame, matrix, (width, height))
