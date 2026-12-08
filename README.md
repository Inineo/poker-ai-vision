# Poker Vision AI

Aplikasi desktop real-time untuk mendeteksi dan mengenali kartu remi dari kamera fleksibel (berbagai sudut pandang dan pencahayaan) menggunakan **PySide6**, **OpenCV**, dan **Ultralytics YOLO**.

## Status Milestone

- **M0 — Desktop Shell & Camera Preview** (Selesai)
  - Live feed kamera via OpenCV (`camera/capture.py`) dalam jendela PySide6 (`main.py`).
  - Overlay `LIVE | FPS` dan pembersihan resource kamera saat aplikasi ditutup.
- **M1 — Card Localization** (Berjalan)
  - Interface detektor terpisah (`vision/detector.py`).
  - Baseline `ContourCardDetector` (OpenCV adaptive threshold) dan `YoloCardDetector` (`vision/card_detector.py`).
  - Overlay poligon/bounding box dan status `SCANNING` / `DETECTED`.
- **M2–M5** (Berikutnya): Perspective correction, pengenalan 52 kelas kartu, multi-card tracking, validasi multi-sudut, dan packaging Windows.

## Struktur Project

```text
ai-poker-vision/
├── main.py                  # Jendela utama PySide6 & loop preview
├── camera/
│   └── capture.py           # Wrapper OpenCV VideoCapture
├── vision/
│   ├── detector.py          # Interface CardDetector & CardDetection
│   └── card_detector.py     # ContourCardDetector & YoloCardDetector
├── requirements.txt         # Dependensi Python
└── README.md
```

## Cara Menjalankan

```powershell
pip install -r requirements.txt
python main.py
```

## Study Case: Deteksi Kartu di Alas Meja Bermotif & Pencahayaan Berubah

- **Masalah**: Pada pengujian awal menggunakan *Canny edge detection* dan `min_area=8000`, kartu di atas alas meja bermotif geometris tidak terdeteksi (`0` kartu) karena garis motif memecah kontur kartu dan pencahayaan membuat tepi kartu tidak konsisten.
- **Solusi**:
  1. Mengganti Canny dengan `cv2.adaptiveThreshold` (`ADAPTIVE_THRESH_GAUSSIAN_C`) agar ambang batas menyesuaikan pencahayaan lokal secara otomatis.
  2. Menggunakan `cv2.minAreaRect` dengan filter rasio aspek kartu (`1.15–1.85`) dan `min_area=2500`.
  3. Memisahkan interface `CardDetector` sehingga detektor baseline dapat diganti ke `YoloCardDetector` tanpa mengubah kode UI.
- **Hasil**: Deteksi meningkat dari `0` menjadi `9/12` kartu pada ~16.3 FPS di webcam standar, dengan jalur upgrade langsung ke YOLO untuk menangani kartu yang berdekatan atau sedikit buram.
