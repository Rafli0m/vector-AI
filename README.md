# Vector AI — Plant Crop, Pest & Disease Recognition (`ConvNeXt-Tiny` Multi-Head)

Model AI untuk mendeteksi **jenis tanaman** (`chili`, `corn`, `rice`) sekaligus **kondisi hama, penyakit, defisiensi nutrisi, stres, atau sehat** (**77 kelas**) dalam satu kali inferensi menggunakan arsitektur **Multi-Head ConvNeXt-Tiny**.

Repository ini sudah menyertakan bobot model hasil training penuh **15 epoch di Google Colab** (`best_model.pt` pada Epoch 11) yang telah diekspor ke format **ONNX FP16-weights** (`checkpoints/plant_convnext_multihead.onnx`, **`53.28 MB`**), sehingga bisa langsung dijalankan via **FastAPI** tanpa harus mengunduh PyTorch (~2 GB) dan tanpa mengunduh ulang dataset mentah.

---

## Ringkasan Performa Model (Test Set — 6.693 Gambar Uji)

Hasil evaluasi checkpoint terbaik (`best_model.pt`, Epoch 11) pada data uji (`checkpoints/test_evaluation.json`, 6.693 gambar yang belum pernah dilihat saat training/validasi):

| Metrik | Nilai |
| --- | --- |
| **Akurasi Jenis Tanaman (`chili` / `corn` / `rice`)** | **98.92%** |
| **Akurasi Gabungan (Tanaman + 77 Kondisi)** | **88.41%** |
| **Mean Macro F1** | **0.8381** |
| **Chili (`18` kelas, `1.296` gambar uji)** | Acc `92.21%` · Macro F1 `0.7754` · Weighted F1 `0.9194` |
| **Corn (`15` kelas, `1.811` gambar uji)** | Acc `90.94%` · Macro F1 `0.8990` · Weighted F1 `0.9074` |
| **Rice (`44` kelas, `3.586` gambar uji)** | Acc `86.78%` · Macro F1 `0.8398` · Weighted F1 `0.8675` |

> Log training per epoch tersedia di [`checkpoints/training_history.csv`](checkpoints/training_history.csv) dan metrik per kelas tersedia di [`checkpoints/test_evaluation.json`](checkpoints/test_evaluation.json).

---

## Struktur Folder Penting

```text
vector-AI/
├── checkpoints/
│   ├── plant_convnext_multihead.onnx   # Model terlatih siap pakai (53.28 MB, ONNX Runtime)
│   ├── label_maps.json                 # Pemetaan 3 tanaman & 77 kelas kondisi
│   ├── training_history.csv            # Riwayat metrik training 15 epoch
│   └── test_evaluation.json            # Hasil evaluasi lengkap pada 6.693 gambar test
├── src/
│   ├── api_server.py                   # FastAPI server (/health, /classes, /predict)
│   ├── predict.py                      # Modul & CLI inferensi (ONNX tanpa PyTorch / .pt opsional)
│   ├── labels.py                       # Helper label map & preprocessing
│   ├── dataset.py, model.py, train.py, evaluate.py, export_onnx.py
├── requirements-inference.txt          # Dependensi ringan hanya untuk API/inferensi (~100 MB)
├── requirements.txt                    # Dependensi lengkap jika ingin training ulang
├── train_colab.ipynb                   # Notebook training Google Colab
└── README_TRAINING.md                  # Panduan teknis training & dataset
```

---

## Cara Pakai Cepat (Untuk Backend / Integrasi Web)

### 1. Clone & Install Dependensi Ringan (Tanpa PyTorch)

Pastikan **Python 3.10+** sudah terpasang:

```bash
git clone https://github.com/Rafli0m/vector-AI.git
cd vector-AI

# Buat virtual environment (disarankan)
python -m venv .venv

# Aktifkan virtual environment:
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Windows (CMD):
# .venv\Scripts\activate.bat
# Linux / macOS:
# source .venv/bin/activate

# Install paket inferensi ringan (~100 MB, tidak perlu PyTorch)
pip install -r requirements-inference.txt
```

### 2. Jalankan Server FastAPI

```bash
uvicorn src.api_server:app --host 0.0.0.0 --port 8000
```

Secara otomatis `src/api_server.py` akan memuat `checkpoints/plant_convnext_multihead.onnx` dan `checkpoints/label_maps.json`.

- Dokumentasi interaktif Swagger UI dapat dibuka di browser: `http://localhost:8000/docs`
- Opsional: jika ingin menunjuk ke file model lain (mis. `.pt` dari Colab), set environment variable:
  ```bash
  # Windows PowerShell
  $env:MODEL_PATH="checkpoints/plant_convnext_multihead.onnx"
  ```

### 3. Uji via CLI (Tanpa Web Server)

```bash
python src/predict.py path/ke/foto_tanaman.jpg --model checkpoints/plant_convnext_multihead.onnx
```

---

## Dokumentasi Endpoint API

### `GET /health`
Mengecek status server, runtime (`onnxruntime`), ukuran input gambar (`256`), dan daftar tanaman.

Contoh respons:
```json
{
  "status": "ok",
  "model_path": "checkpoints/plant_convnext_multihead.onnx",
  "runtime": "onnxruntime",
  "img_size": 256,
  "crops": ["chili", "corn", "rice"]
}
```

### `GET /classes`
Mengembalikan seluruh daftar label kondisi (`77` kelas) yang dikelompokkan berdasarkan `chili`, `corn`, dan `rice`.

### `POST /predict?top_k=3`
Mengirim gambar untuk diprediksi (`multipart/form-data`, field **`file`**, batas ukuran `20 MB`).

Contoh respons JSON:
```json
{
  "crop": {
    "label": "rice",
    "confidence": 0.9984,
    "probabilities": {
      "chili": 0.0004,
      "corn": 0.0012,
      "rice": 0.9984
    }
  },
  "condition": {
    "label": "disease_leaf_blast",
    "category": "disease",
    "confidence": 0.8921
  },
  "top_conditions": [
    {
      "label": "disease_leaf_blast",
      "category": "disease",
      "confidence": 0.8921
    },
    {
      "label": "disease_brown_spot",
      "category": "disease",
      "confidence": 0.0813
    },
    {
      "label": "healthy",
      "category": "healthy",
      "confidence": 0.0112
    }
  ],
  "top_global": [
    {
      "crop": "rice",
      "label": "disease_leaf_blast",
      "category": "disease",
      "joint_confidence": 0.8907
    }
  ]
}
```

Nilai `condition.category` terdiri dari: `healthy`, `disease`, `pest`, `deficiency`, `stress`, atau `other`.

---

## Contoh Integrasi Laravel & Next.js

### Laravel (`Http::attach`)
```php
use Illuminate\Http\Request;
use Illuminate\Support\Facades\Http;

public function analyzePlant(Request $request)
{
    $request->validate([
        'image' => 'required|image|max:20480', // max 20 MB
    ]);

    $file = $request->file('image');

    $response = Http::timeout(30)
        ->attach(
            'file',
            file_get_contents($file->getRealPath()),
            $file->getClientOriginalName()
        )
        ->post('http://127.0.0.1:8000/predict?top_k=3');

    if ($response->failed()) {
        return response()->json(['error' => 'Inference API error'], 502);
    }

    return $response->json();
}
```

### Next.js (Client / Browser Upload ke FastAPI)
```ts
async function predictPlantImage(file: File, topK = 3) {
  const formData = new FormData();
  formData.append("file", file);

  const res = await fetch(`http://localhost:8000/predict?top_k=${topK}`, {
    method: "POST",
    body: formData,
  });

  if (!res.ok) {
    throw new Error(`Predict failed: ${res.status}`);
  }

  return await res.json();
}
```

---

## Catatan Penggunaan & Batasan Model (Penting untuk UI)

1. **Tampilkan Top-3 Kandidat (`top_conditions`) saat Confidence Rendah:**
   Jika `condition.confidence < 0.75`, disarankan UI Laravel/Next.js ikut menampilkan `top_conditions` sebagai diagnosis pembanding kepada pengguna (misalnya *"Kemungkinan utama: ..., Alternatif lain: ..."*). Beberapa hama berkerabat dekat memiliki kemiripan visual tinggi — khususnya beberapa kelas pada test set dengan F1 lebih rendah seperti pada cabai (`pest_thrips`, `disease_blight`, `disease_viral_infection`, `disease_leaf_spot`) maupun hama padi yang mirip (`pest_white_backed_planthopper`, `pest_rice_leaf_caterpillar`, `pest_paddy_stem_maggot`).
2. **Kualitas Foto Input:**
   Model bekerja paling optimal pada foto close-up bagian daun, buah, atau batang yang menunjukkan gejala atau hama secara jelas (hindari gambar buram, terlalu jauh, atau penuh teks watermark).
3. **Training Ulang / Ekspor Manual:**
   Dataset mentah (`dataset_split/` & `dataset_split_280.tar`) serta file checkpoint PyTorch (`.pt`) sengaja dikecualikan dari repository GitHub karena melebihi batas ukuran file GitHub. Untuk panduan melatih ulang atau mengekspor ulang model dari `.pt`, lihat [`README_TRAINING.md`](README_TRAINING.md).
