# Poker Vision AI

Aplikasi desktop real-time untuk mendeteksi dan mengenali kartu remi dalam permainan **Texas Hold'em Poker** dari kamera fleksibel (berbagai sudut pandang dan pencahayaan) menggunakan **PySide6**, **OpenCV**, dan **Ultralytics YOLO**.

## Goal Project

Membangun sistem visi komputer yang mampu membaca kartu meja (*community cards*) dan kartu pemain (*hole cards*) pada permainan **Texas Hold'em** secara real-time, stabil saat kartu bergerak, dan akurat di berbagai kondisi pencahayaan maupun sudut kamera.

## Progress Milestone

- **M0 — Desktop Shell & Camera Preview** (Selesai)
  - Live feed kamera via OpenCV (`camera/capture.py`) dalam jendela PySide6 (`main.py`).
  - Overlay `LIVE | FPS`, pembersihan resource kamera saat tutup, serta `dev_run.py` untuk auto-restart saat development.
- **M1 — Card Localization** (Selesai)
  - Interface detektor terpisah (`vision/detector.py`).
  - Baseline `ContourCardDetector` dan `YoloCardDetector` (`vision/card_detector.py`).
  - Model `YOLO11n` terlatih (`models/card_detector.pt`) dengan hasil validasi: **Precision 0.999**, **Recall 1.0**, **mAP50 1.0**, **mAP50-95 0.926** (~29.1 ms/frame CPU).
- **M2 — Perspective Correction & Recognition** (Selesai)
  - Normalisasi perspektif 4 sudut (`vision/perspective.py`) dan interface pengenalan 52 kelas kartu (`vision/recognizer.py`) dengan fallback `UNCERTAIN`.
  - Integrasi model `YOLO11n` 52-kelas (`models/cards_52.pt`, dilatih 50 epoch di Google Colab T4 GPU) yang langsung mendeteksi kotak dan label kartu (`2S..AC`) secara real-time.
- **M3 — Multi-Card Tracking** (Selesai)
  - Tracker berbasis IoU (`vision/tracker.py`) dengan *temporal smoothing* 8 frame (`NEW`, `TENTATIVE`, `STABLE`, `UNCERTAIN`, `LOST`) agar ID dan label kartu stabil saat bergerak.
- **M4 — Flexible Camera & Optimization** (Berjalan)
  - Auto-adjust pencahayaan menggunakan CLAHE (LAB L-channel), shortcut keyboard (`C` ganti kamera, `F` fullscreen), optimasi inferensi 2-frame sekali, serta fallback jarak dekat.
- **M5 — Packaging & Polish** (Selesai)
  - Konfigurasi eksternal (`config.json` & `config.py`) untuk camera index, path model, dan threshold.
  - Logging error & performa ke `logs/poker_vision.log` (tanpa menyimpan frame kamera).
  - Build aplikasi Windows standalone (`dist/PokerVisionAI/PokerVisionAI.exe`) menggunakan PyInstaller.

## Struktur Project

```text
ai-poker-vision/
├── main.py                  # Jendela utama PySide6 & loop preview
├── dev_run.py               # Auto-reloader untuk development
├── camera/
│   └── capture.py           # Wrapper OpenCV VideoCapture
├── vision/
│   ├── detector.py          # Interface CardDetector & CardDetection
│   ├── card_detector.py     # ContourCardDetector & YoloCardDetector
│   ├── perspective.py       # Normalisasi perspektif 4 sudut kartu
│   ├── recognizer.py        # Interface CardRecognizer & YoloCardRecognizer (52 kelas)
│   └── tracker.py           # CardTracker (M3 IoU + temporal smoothing)
├── requirements.txt         # Dependensi Python
└── README.md
```

## Cara Menjalankan

```powershell
pip install -r requirements.txt
python main.py
```

Untuk mode development (auto-restart saat ada perubahan file `.py`):

```powershell
python dev_run.py
```

## Study Case: Dari OpenCV Baseline ke YOLO11n untuk Texas Hold'em

1. **Masalah Awal**: Detektor *Canny edge* gagal di atas alas meja bermotif geometris (`0` kartu terdeteksi). Setelah diganti ke `cv2.adaptiveThreshold` + `cv2.minAreaRect`, deteksi naik ke `9/12` kartu, namun masih rentan terhadap kartu yang berdekatan, buram saat bergerak, atau objek background terang.
2. **Solusi**:
   - Mengambil sampel video dari webcam asli, mengekstrak frame, dan melabeli 30 gambar menggunakan fitur Auto Label Roboflow.
   - Melatih model ringan `YOLO11n` selama 50 epoch (`imgsz=512`) secara lokal di CPU.
   - Memasang bobot `models/card_detector.pt` ke `YoloCardDetector` melalui interface `CardDetector` tanpa mengubah alur UI.
3. **Hasil**: Model mencapai **mAP50 1.0** dan **mAP50-95 0.926** pada set validasi, mampu mendeteksi kartu secara konsisten untuk skenario Texas Hold'em.

### Study Case 2: Model 52-Kelas Hanya Mendeteksi Pojok Kartu (Two-Stage Pipeline)

1. **Masalah**: Dataset publik 52-kelas (`cards_52`) hanya melabeli **pojok kecil kartu** (angka & bunga), bukan seluruh badan kartu. Akibatnya, saat dipakai langsung sebagai detektor utama, kotak deteksi menyusut ke pojok kartu dan banyak kartu gagal terbaca dari jarak webcam.
2. **Solusi (Two-Stage Pipeline)**:
   - **Stage 1 (Localization)**: Menggunakan `models/card_detector.pt` (dilatih di dataset kamera sendiri) untuk mendeteksi **kotak penuh seluruh kartu**.
   - **Stage 2 (Recognition)**: Meng-crop area kartu dari Stage 1, lalu mengirimkannya ke `models/cards_52.pt` untuk membaca rank & suit (`2S..AC`), dengan fallback `UNCERTAIN` jika belum terbaca.
3. **Hasil**: Kotak penuh seluruh kartu tetap stabil terdeteksi, sementara pengenalan rank/suit berjalan terpisah pada crop kartu tanpa mengorbankan kualitas lokalisasi.

### Study Case 3: FPS Drop ke ~3 FPS akibat Inferensi Per-Crop

1. **Masalah**: Menjalankan `cards_52.pt` di dalam loop untuk setiap kartu yang terdeteksi menyebabkan inferensi YOLO dipanggil `N` kali per frame (misal 10 kartu = 10x inferensi di CPU), sehingga FPS turun drastis ke ~3 FPS dan crop kecil dari jarak webcam sulit terbaca.
2. **Solusi**: Menjalankan `cards_52.pt` **1 kali saja pada full frame**, lalu mencocokkan titik tengah tiap deteksi pojok kartu ke bounding box kartu penuh (`card_detector.pt`) yang melingkupinya.
3. **Hasil**: Beban inferensi turun dari `N+1` kali menjadi maksimal `2` kali per frame, mengembalikan FPS ke kondisi responsif.

### Study Case 4: Optimasi CPU, Pencahayaan, & Jarak Dekat

1. **Masalah**: Menjalankan dua model YOLO di setiap frame (60 FPS) membebani CPU, pencahayaan redup/terang memengaruhi akurasi, dan kartu jarak dekat (`25–30 cm`) tidak terdeteksi oleh `card_detector.pt` yang dilatih di jarak ~60 cm.
2. **Solusi**:
   - Mengatur timer ke `33 ms` (~30 FPS) dan menjalankan `cards_52.pt` setiap 2 frame sekali (dibantu *temporal smoothing* `CardTracker`).
   - Menambahkan normalisasi pencahayaan otomatis menggunakan **CLAHE** sebelum deteksi.
   - Menambahkan fallback `ContourCardDetector(min_area=5000, max_area=120000)` saat `card_detector.pt` tidak menemukan kartu di jarak dekat.
3. **Hasil**: Beban CPU berkurang signifikan, deteksi lebih tahan perubahan cahaya, dan kartu jarak dekat tetap terbaca.
