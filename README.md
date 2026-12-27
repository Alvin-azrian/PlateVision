# PlateVision

Web app Computer Vision untuk deteksi plat kendaraan Indonesia.

## Stack
- Frontend: Next.js + TypeScript + Tailwind CSS
- Backend: Python + FastAPI + Ultralytics YOLO + EasyOCR + OpenCV
- Input: upload gambar atau kamera browser
- Output: kotak deteksi, teks OCR, dan lookup kode registrasi

## Penting: model YOLO
Project ini sudah menyiapkan pipeline YOLO, tetapi **bobot model deteksi plat (`best.pt`) tidak disertakan**. Model YOLO umum tidak otomatis mengenali plat nomor. Kamu harus menaruh bobot model yang memang dilatih untuk kelas `license_plate` di `backend/models/best.pt`, atau mengatur `PLATE_MODEL_PATH`.

Jangan mengklaim sistem sudah akurat sebelum diuji dengan dataset plat Indonesia.

## Menjalankan di Windows

### 1. Backend
Install Python 3.10 atau 3.11, lalu buka terminal di folder `backend`:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Taruh model `best.pt` pada `backend/models/best.pt`, kemudian:

```powershell
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Backend: http://localhost:8000
Dokumentasi API: http://localhost:8000/docs

### 2. Frontend
Buka terminal kedua di folder `frontend`:

```powershell
npm install
Copy-Item .env.local.example .env.local
npm run dev
```

Buka http://localhost:3000

## Kamera
Kamera browser biasanya membutuhkan HTTPS saat website sudah online. Di localhost, browser mengizinkan akses kamera. Berikan izin kamera saat diminta.

## Deployment
- Frontend Next.js: deploy ke Vercel.
- Backend FastAPI + model: deploy ke server/container Python yang mendukung dependensi PyTorch dan ukuran model, misalnya VPS atau layanan container. Jangan mengandalkan Vercel untuk menjalankan model YOLO besar tanpa mengecek batas runtime.
- Setelah backend online, set `NEXT_PUBLIC_API_URL` di Vercel ke URL backend HTTPS.
- Tambahkan CORS origin frontend pada `CORS_ORIGINS` backend.

## Batasan identifikasi wilayah
Kode awalan plat hanya menunjukkan wilayah registrasi. Hasil bukan lokasi kendaraan saat ini dan bukan identitas pemilik. Dataset `region_codes.json` adalah contoh awal yang perlu diverifikasi dan dilengkapi dengan tabel resmi kode registrasi serta kode seri wilayah sebelum dipakai sebagai hasil final.


!pip install roboflow

from roboflow import Roboflow
rf = Roboflow(api_key="RHZXPzsA5Bw5JImXdjRN")
project = rf.workspace("tetsu").project("plat-nomor-kendaraan-indonesia-n8vnc")
version = project.version(12)
dataset = version.download("yolov11")
                
