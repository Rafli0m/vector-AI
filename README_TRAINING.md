# Panduan Training & Integrasi Model ConvNeXt Multi-Head

Proyek ini melatih **1 model `ConvNeXt-Tiny` Multi-Head** yang langsung memprediksi:
1. **Jenis Tanaman (`crop_head`):** `chili`, `corn`, `rice` (3 kelas)
2. **Jenis Penyakit / Hama / Gangguan (`condition_heads`):** 18 kelas cabai, 15 kelas jagung, 44 kelas padi (**77 kondisi terkurasi & bebas duplikat/kebocoran**, total **66.858 gambar** teroptimasi sisi maks `512px`, ukuran total **2,06 GB**)

## Struktur Proyek
- `dataset_split/` — Dataset bersih `train` (53.472), `val` (6.693), `test` (6.693) beresolusi maksimal `512px` (`2,06 GB`).
- `dataset_split_280.tar` — Paket siap upload ke Google Colab berisi seluruh 66.858 gambar beresolusi maksimal `280px` (**`1.114,3 MB` / `~1,09 GB`**) agar upload Drive & CPU decode jauh lebih cepat.
- `train_colab.ipynb` — Notebook Google Colab siap klik (*Run All*) yang memanggil pipeline `src/` secara otomatis.
- `scripts/build_colab_tar.py` — Script pembuat ulang `dataset_split_280.tar` (atau ukuran kustom lainnya).
- `src/dataset.py` — Loader multi-komoditas, augmentasi *on-the-fly*, `WeightedRandomSampler` (`alpha=0.5`), dan bobot *loss* kelas minoritas.
- `src/model.py` — Arsitektur `ConvNeXtMultiHeadClassifier` (`tiny` / `small`) + `forward_tuple` untuk ekspor ONNX.
- `src/train.py` — Pipeline training cepat (warmup *frozen backbone*, `channels_last` + `cudnn.benchmark`, `persistent_workers`, AMP FP16 di CUDA, *Early Stopping* `--patience`, dan simpan `best_model.pt` berbasis `mean_macro_f1`).
- `src/evaluate.py` — Evaluasi lengkap pada `dataset_split/*/test` (Crop Acc, Joint Acc, Macro F1 per tanaman, & 5 kelas F1 terendah).
- `src/export_onnx.py` — Ekspor `best_model.pt` ke `.onnx` + verifikasi paritas numerik PyTorch vs ONNXRuntime.
- `src/predict.py` — Prediksi CLI / Python class (mendukung `.pt` maupun `.onnx`).
- `src/api_server.py` — Server FastAPI siap pakai (`/health`, `/classes`, `/predict`).

---

## 1. Uji Coba Cepat di Laptop (Smoke Test)
```bash
python src/train.py --smoke-test --no-pretrained --out-dir _smoke_test_ckpt
```

## 2. Training Penuh di Google Colab (GPU Gratis T4)
Sudah tersedia file siap upload **`dataset_split_280.tar` (`1.114,3 MB` / `~1,09 GB`)** sehingga langsung muat di **Google Drive gratis (15 GB)** dan jauh lebih cepat diekstrak maupun di-*decode* di Colab:

1. Upload **`train_colab.ipynb`**, **`dataset_split_280.tar`**, folder **`src/`**, dan **`requirements.txt`** ke Google Drive (misal `MyDrive/plant_ai/`).
   *(Opsional: jika ingin resolusi penuh `512px`, bungkus manual dengan `tar -cf dataset_split.tar dataset_split`.)*
2. Di Google Drive, buka **`train_colab.ipynb`** dengan **Google Colaboratory**, pilih **Runtime → Change runtime type → T4 GPU**, lalu jalankan (**Run all**). Notebook secara default memakai **Mode Cepat (~3× lebih cepat)** atau bisa langsung diubah ke `MODE = "full"` pada sel training.

   Atau jika ingin menjalankan manual lewat sel Python Colab:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')

   !tar -xf /content/drive/MyDrive/plant_ai/dataset_split_280.tar -C /content/
   !pip install -q -r /content/drive/MyDrive/plant_ai/requirements.txt

   !python /content/drive/MyDrive/plant_ai/src/train.py \
     --split-root /content/dataset_split \
     --out-dir /content/drive/MyDrive/plant_ai/checkpoints \
     --arch tiny \
     --img-size 224 \
     --epochs 10 \
     --freeze-epochs 1 \
     --batch-size 64 \
     --epoch-samples 26000 \
     --patience 4 \
     --lr 5e-4 \
     --num-workers 2
   ```
   *(Atau untuk training penuh tanpa batas sampel per epoch: gunakan `--img-size 256 --epochs 15 --epoch-samples 0 --patience 4`. Jika sesi Colab terputus di tengah jalan, lanjutkan dengan `--resume /content/drive/MyDrive/plant_ai/checkpoints/last_model.pt`.)*
4. Evaluasi model terbaik pada data `test`:
   ```bash
   python /content/drive/MyDrive/plant_ai/src/evaluate.py --split-root /content/dataset_split --checkpoint /content/drive/MyDrive/plant_ai/checkpoints/best_model.pt --split test --num-workers 2
   ```
5. Ekspor ke ONNX:
   ```bash
   python /content/drive/MyDrive/plant_ai/src/export_onnx.py --checkpoint /content/drive/MyDrive/plant_ai/checkpoints/best_model.pt --onnx-out /content/drive/MyDrive/plant_ai/checkpoints/plant_convnext_multihead.onnx
   ```

---

## 3. Menjalankan Server API (Untuk Laravel & Next.js)
```bash
uvicorn src.api_server:app --host 0.0.0.0 --port 8000
```
Endpoint yang tersedia:
- `GET http://127.0.0.1:8000/health`
- `GET http://127.0.0.1:8000/classes`
- `POST http://127.0.0.1:8000/predict` (form-data field `file`)

### Contoh Pemanggilan dari Laravel (Controller)
```php
use Illuminate\Http\Request;
use Illuminate\Support\Facades\Http;

public function detect(Request $request)
{
    $request->validate(['image' => 'required|image|max:10240']);
    $file = $request->file('image');

    $response = Http::timeout(30)
        ->attach('file', file_get_contents($file->getRealPath()), $file->getClientOriginalName())
        ->post(env('PLANT_AI_URL', 'http://127.0.0.1:8000/predict'));

    return response()->json($response->json(), $response->status());
}
```

### Contoh Pemanggilan dari Next.js (App Router API Route)
```ts
// app/api/detect/route.ts
import { NextRequest, NextResponse } from "next/server";

export async function POST(req: NextRequest) {
  const formData = await req.formData();
  const res = await fetch(process.env.PLANT_AI_URL || "http://127.0.0.1:8000/predict", {
    method: "POST",
    body: formData,
  });
  const data = await res.json();
  return NextResponse.json(data, { status: res.status });
}
```
