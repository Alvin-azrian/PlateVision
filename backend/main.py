
import os
import re
import json
import base64
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import easyocr

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from ultralytics import YOLO


# ==========================================
# KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = Path(
    os.getenv(
        "PLATE_MODEL_PATH",
        str(BASE_DIR / "models" / "best.pt")
    )
)

DATA_PATH = BASE_DIR / "data" / "region_codes.json"

app = FastAPI(
    title="PlateVision API",
    version="3.3.0"
)

origins = [
    x.strip()
    for x in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:3000"
    ).split(",")
    if x.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

model = None
reader = None
regions = {}


class PlateLookupRequest(BaseModel):
    plate_text: str


# ==========================================
# LOAD MODEL
# ==========================================

@app.on_event("startup")
def load_services():
    global model, reader, regions

    if MODEL_PATH.exists():
        model = YOLO(str(MODEL_PATH))
        print("[MODEL] YOLO berhasil dimuat.")
        print("[MODEL] Kelas:", model.names)
    else:
        print("[ERROR] Model tidak ditemukan:", MODEL_PATH)

    reader = easyocr.Reader(["en"], gpu=False)
    print("[OCR] EasyOCR berhasil dimuat.")

    if DATA_PATH.exists():
        try:
            regions = json.loads(
                DATA_PATH.read_text(encoding="utf-8")
            )
            print("[DATA] Data wilayah berhasil dimuat.")
            print("[DATA] Jumlah kode:", len(regions))
        except Exception as error:
            print("[ERROR] JSON:", error)
            regions = {}


# ==========================================
# ENDPOINT DASAR
# ==========================================

@app.get("/")
def root():
    return {
        "app": "PlateVision API",
        "version": "3.3.0",
        "status": "running"
    }


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "ocr_loaded": reader is not None,
        "region_data_loaded": bool(regions)
    }


# ==========================================
# NORMALISASI PLAT
# ==========================================

def normalize_plate(text):
    if not text:
        return ""

    return re.sub(
        r"[^A-Z0-9]",
        "",
        str(text).upper()
    )


def parse_plate(text):
    clean = normalize_plate(text)

    if not clean:
        return None

    prefixes = sorted(
        regions.keys(),
        key=len,
        reverse=True
    )

    for prefix in prefixes:
        if clean.startswith(prefix):
            remainder = clean[len(prefix):]

            match = re.fullmatch(
                r"([0-9]{1,4})([A-Z]{0,3})",
                remainder
            )

            if match:
                number, suffix = match.groups()

                return {
                    "prefix": prefix,
                    "number": number,
                    "suffix": suffix,
                    "normalized": f"{prefix}{number}{suffix}"
                }

    for prefix in prefixes:
        if clean.endswith(prefix):
            remainder = clean[:-len(prefix)]

            match = re.fullmatch(
                r"([0-9]{1,4})([A-Z]{0,3})",
                remainder
            )

            if match:
                number, suffix = match.groups()

                return {
                    "prefix": prefix,
                    "number": number,
                    "suffix": suffix,
                    "normalized": f"{prefix}{number}{suffix}"
                }

    return None


def format_plate(text):
    parsed = parse_plate(text)

    if not parsed:
        return normalize_plate(text)

    result = f"{parsed['prefix']} {parsed['number']}"

    if parsed["suffix"]:
        result += f" {parsed['suffix']}"

    return result


# ==========================================
# PENCARIAN WILAYAH
# ==========================================

def lookup_region(plate):
    parsed = parse_plate(plate)

    if not parsed:
        return None

    prefix = parsed["prefix"]
    region_data = regions.get(prefix)

    if not region_data:
        return None

    suffix = parsed.get("suffix", "")
    series_code = suffix[0] if suffix else ""

    series_data = region_data.get("series", {})
    city = series_data.get(series_code)

    if city:
        note = (
            f"Kabupaten/kota dikenali berdasarkan "
            f"kode seri {series_code}."
        )
    else:
        city = region_data.get(
            "city",
            "Belum dapat dipastikan"
        )

        note = (
            "Kode provinsi dikenali, tetapi "
            "kabupaten/kota belum dapat dipastikan."
        )

    return {
        "prefix": prefix,
        "province": region_data.get(
            "province",
            "Belum diketahui"
        ),
        "city": city,
        "series_code": series_code,
        "coverage": region_data.get("coverage", []),
        "note": note
    }


# ==========================================
# LOOKUP MANUAL
# ==========================================

@app.post("/api/lookup")
def lookup_plate(request: PlateLookupRequest):

    plate_text = request.plate_text.strip().upper()

    if not plate_text:
        raise HTTPException(
            status_code=400,
            detail="Nomor plat belum diisi."
        )

    parsed = parse_plate(plate_text)

    if not parsed:
        return {
            "valid": False,
            "plate_text": normalize_plate(plate_text),
            "region": None,
            "message": "Data wilayah nomor plat belum tersedia di database"
        }

    formatted_text = format_plate(plate_text)
    region = lookup_region(plate_text)

    if not region:
        return {
            "valid": False,
            "plate_text": formatted_text,
            "region": None,
            "message": "Kode wilayah tidak ditemukan."
        }

    return {
        "valid": True,
        "plate_text": formatted_text,
        "region": region,
        "message": "Nomor plat berhasil diproses."
    }


# ==========================================
# PREPROCESSING OCR
# ==========================================

def preprocess_plate(crop):

    variants = []

    if crop is None or crop.size == 0:
        return variants

    height, width = crop.shape[:2]

    if height < 5 or width < 10:
        return variants

    # Perbesar area plat.
    scale = max(
        3,
        min(5, 1200 // max(width, 1))
    )

    resized = cv2.resize(
        crop,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC
    )

    variants.append(resized)

    gray = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2GRAY
    )

    variants.append(gray)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    variants.append(enhanced)

    _, threshold = cv2.threshold(
        enhanced,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    variants.append(threshold)

    return variants


# ==========================================
# MEMBACA BARIS UTAMA PLAT
# ==========================================

def extract_main_line(results, image_height):
    """
    Memilih baris teks utama.
    Baris tanggal di bagian bawah plat
    tidak langsung digabungkan.
    """

    if not results:
        return "", 0.0

    items = []

    for item in results:
        points, text, confidence = item

        text = normalize_plate(text)

        if not text:
            continue

        y_values = [point[1] for point in points]
        x_values = [point[0] for point in points]

        center_y = sum(y_values) / len(y_values)
        center_x = sum(x_values) / len(x_values)

        items.append({
            "text": text,
            "confidence": float(confidence),
            "center_y": center_y,
            "center_x": center_x,
            "height": max(y_values) - min(y_values)
        })

    if not items:
        return "", 0.0

    # Kelompokkan teks berdasarkan posisi vertikal.
    lines = []

    for item in sorted(
        items,
        key=lambda x: x["center_y"]
    ):
        matched = False

        for line in lines:
            average_y = sum(
                x["center_y"] for x in line
            ) / len(line)

            tolerance = max(
                image_height * 0.12,
                item["height"] * 0.8
            )

            if abs(item["center_y"] - average_y) <= tolerance:
                line.append(item)
                matched = True
                break

        if not matched:
            lines.append([item])

    candidates = []

    for line in lines:
        line = sorted(
            line,
            key=lambda x: x["center_x"]
        )

        text = "".join(
            item["text"] for item in line
        )

        confidence = sum(
            item["confidence"] for item in line
        ) / len(line)

        parsed = parse_plate(text)

        score = confidence

        if parsed:
            score += 2.0

        # Baris plat biasanya memiliki lebih banyak karakter
        # dibandingkan baris tanggal.
        if 6 <= len(text) <= 9:
            score += 0.5

        candidates.append({
            "text": text,
            "confidence": confidence,
            "score": score
        })

    if not candidates:
        return "", 0.0

    candidates.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    best = candidates[0]

    return best["text"], best["confidence"]


# ==========================================
# OCR UTAMA
# ==========================================

def read_plate(crop):

    global reader

    if reader is None:
        return "", 0.0

    variants = preprocess_plate(crop)

    candidates = []

    for index, image in enumerate(variants, start=1):

        try:
            results = reader.readtext(
                image,
                detail=1,
                paragraph=False,
                allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
                decoder="greedy",
                text_threshold=0.6,
                low_text=0.4,
                link_threshold=0.4
            )

            if not results:
                continue

            text, confidence = extract_main_line(
                results,
                image.shape[0]
            )

            if not text:
                continue

            parsed = parse_plate(text)

            score = confidence

            if parsed:
                score += 2.0

            # Penalti untuk teks yang terlalu panjang.
            if len(text) > 9:
                score -= 1.0

            candidates.append({
                "text": text,
                "confidence": confidence,
                "score": score
            })

            print(
                f"[OCR] Metode {index}: "
                f"{text} | "
                f"confidence={confidence:.3f} | "
                f"valid={parsed is not None}"
            )

        except Exception as error:
            print("[OCR ERROR]", error)

    if not candidates:
        return "", 0.0

    candidates.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    best = candidates[0]

    print(
        "[OCR TERBAIK]",
        best["text"],
        "| confidence:",
        round(best["confidence"], 3)
    )

    return best["text"], best["confidence"]


# ==========================================
# DETEKSI PLAT
# ==========================================

@app.post("/api/detect")
async def detect(file: UploadFile = File(...)):

    global model, reader

    print("\n========== DETEKSI BARU ==========")

    if (
        not file.content_type
        or not file.content_type.startswith("image/")
    ):
        raise HTTPException(
            status_code=400,
            detail="File harus berupa gambar."
        )

    raw = await file.read()

    if len(raw) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Ukuran gambar maksimal 10 MB."
        )

    image = cv2.imdecode(
        np.frombuffer(raw, np.uint8),
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Gambar tidak dapat dibaca."
        )

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model YOLO belum tersedia."
        )

    if reader is None:
        reader = easyocr.Reader(["en"], gpu=False)

    height, width = image.shape[:2]

    print(f"[IMAGE] Ukuran: {width} x {height}")

    predictions = model.predict(
        image,
        imgsz=1280,
        conf=0.15,
        iou=0.45,
        max_det=10,
        verbose=False
    )

    detections = []
    annotated = image.copy()

    total_boxes = sum(
        len(pred.boxes) for pred in predictions
    )

    print("[YOLO] Total objek ditemukan:", total_boxes)

    for pred in predictions:

        for box in pred.boxes:

            x1, y1, x2, y2 = [
                int(v) for v in box.xyxy[0].tolist()
            ]

            confidence = float(box.conf[0])

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(width, x2)
            y2 = min(height, y2)

            box_width = x2 - x1
            box_height = y2 - y1

            if box_width <= 0 or box_height <= 0:
                continue

            ratio = box_width / max(box_height, 1)

            if ratio < 1.0 or ratio > 8.0:
                continue

            # Margin kecil agar tulisan sekitar tidak ikut terbaca.
            margin_x = int(box_width * 0.30)
            margin_y = int(box_height * 0.15)

            crop_x1 = max(0, x1 - margin_x)
            crop_y1 = max(0, y1 - margin_y)
            crop_x2 = min(width, x2 + margin_x)
            crop_y2 = min(height, y2 + margin_y)

            crop = image[
                crop_y1:crop_y2,
                crop_x1:crop_x2
            ]

            if crop.size == 0:
                continue

            print("[OCR] Membaca area plat...")

            plate_text, ocr_confidence = read_plate(crop)

            parsed = parse_plate(plate_text)

            if parsed:
                formatted_text = format_plate(plate_text)
                region = lookup_region(plate_text)
                label = formatted_text

                print("[RESULT] Plat:", formatted_text)

                if region:
                    print("[RESULT] Provinsi:", region["province"])
                    print("[RESULT] Wilayah:", region["city"])

            else:
                formatted_text = normalize_plate(plate_text)
                region = None
                label = (
                    formatted_text
                    if formatted_text
                    else "TEKS BELUM TERBACA"
                )

                print("[RESULT] Format plat belum valid.")

            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                (0, 165, 255),
                3
            )

            cv2.putText(
                annotated,
                label,
                (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 165, 255),
                2
            )

            detections.append({
                "plate_text": formatted_text,
                "confidence": confidence,
                "ocr_confidence": ocr_confidence,
                "region": region,
                "box": [x1, y1, x2, y2]
            })

    # ======================================
    # HASIL GAMBAR
    # ======================================

    ok, encoded = cv2.imencode(
        ".jpg",
        annotated,
        [int(cv2.IMWRITE_JPEG_QUALITY), 90]
    )

    image_b64 = (
        base64.b64encode(
            encoded.tobytes()
        ).decode("ascii")
        if ok else None
    )

    message = (
        "Plat nomor berhasil dideteksi."
        if detections
        else "YOLO belum menemukan objek plat nomor."
    )

    print("[FINAL] Total deteksi:", len(detections))
    print("========== SELESAI ==========\n")

    return {
        "detections": detections,
        "annotated_image": image_b64,
        "message": message
    }
