
import json
import re
from pathlib import Path

import cv2
import easyocr
import numpy as np
import streamlit as st
from ultralytics import YOLO


# ==========================================
# KONFIGURASI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "backend" / "models" / "best.pt"
DATA_PATH = BASE_DIR / "backend" / "data" / "region_codes.json"

st.set_page_config(
    page_title="PlateVision",
    page_icon="🚘",
    layout="wide"
)


# ==========================================
# CSS TAMPILAN
# ==========================================

st.markdown("""
<style>
.block-container {
    max-width: 1150px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: 800;
    margin-bottom: 5px;
    color: #2563EB;
}

.subtitle {
    text-align: center;
    color: #888888;
    font-size: 16px;
    margin-bottom: 25px;
}

.section-description {
    color: #888888;
    font-size: 14px;
    margin-top: -8px;
    margin-bottom: 18px;
}

div.stButton > button[kind="primary"],
div.stFormSubmitButton > button[kind="primary"] {
    background-color: #2563EB;
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 48px;
    font-weight: 600;
}

div.stButton > button[kind="primary"]:hover,
div.stFormSubmitButton > button[kind="primary"]:hover {
    background-color: #1D4ED8;
    color: white;
    border: none;
}

.result-card {
    padding: 18px;
    border-radius: 12px;
    border: 1px solid rgba(128,128,128,0.25);
    margin-bottom: 12px;
}

.image-title {
    font-size: 15px;
    font-weight: 700;
    margin-bottom: 8px;
}

.footer {
    text-align: center;
    color: #888888;
    font-size: 13px;
    padding-top: 10px;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODEL DAN DATA
# ==========================================

@st.cache_resource
def load_services():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {MODEL_PATH}"
        )

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"File data wilayah tidak ditemukan: {DATA_PATH}"
        )

    model = YOLO(str(MODEL_PATH))
    reader = easyocr.Reader(["en"], gpu=False)

    with open(DATA_PATH, "r", encoding="utf-8") as file:
        regions = json.load(file)

    return model, reader, regions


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


def parse_plate(text, regions):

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

    return None


def format_plate(text, regions):

    parsed = parse_plate(text, regions)

    if not parsed:
        return normalize_plate(text)

    result = (
        f"{parsed['prefix']} "
        f"{parsed['number']}"
    )

    if parsed["suffix"]:
        result += f" {parsed['suffix']}"

    return result


# ==========================================
# PENCARIAN WILAYAH
# ==========================================

def lookup_region(plate, regions):

    parsed = parse_plate(plate, regions)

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
# PREPROCESSING OCR
# ==========================================

def preprocess_plate(crop):

    variants = []

    if crop is None or crop.size == 0:
        return variants

    height, width = crop.shape[:2]

    if height < 5 or width < 10:
        return variants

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

def extract_main_line(results, image_height, regions):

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

        parsed = parse_plate(text, regions)

        score = confidence

        if parsed:
            score += 2.0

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
# OCR PLAT
# ==========================================

def read_plate(crop, reader, regions):

    variants = preprocess_plate(crop)
    candidates = []

    for image in variants:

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
                image.shape[0],
                regions
            )

            if not text:
                continue

            parsed = parse_plate(text, regions)

            score = confidence

            if parsed:
                score += 2.0

            if len(text) > 9:
                score -= 1.0

            candidates.append({
                "text": text,
                "confidence": confidence,
                "score": score
            })

        except Exception as error:
            print("[OCR ERROR]", error)

    if not candidates:
        return "", 0.0

    candidates.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    best = candidates[0]

    return best["text"], best["confidence"]


# ==========================================
# DETEKSI PLAT DARI FOTO
# ==========================================

def detect_plates(image, model, reader, regions):

    height, width = image.shape[:2]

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

    for pred in predictions:

        for box in pred.boxes:

            x1, y1, x2, y2 = [
                int(v) for v in box.xyxy[0].tolist()
            ]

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

            plate_text, _ = read_plate(
                crop,
                reader,
                regions
            )

            parsed = parse_plate(
                plate_text,
                regions
            )

            if parsed:
                formatted_text = format_plate(
                    plate_text,
                    regions
                )
            else:
                formatted_text = normalize_plate(
                    plate_text
                )

            label = (
                formatted_text
                if formatted_text
                else "TEKS BELUM TERBACA"
            )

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
                "plate_text": formatted_text
            })

    return annotated, detections


# ==========================================
# SESSION STATE
# ==========================================

default_states = {
    "plate_input": "",
    "region_result": None,
    "annotated_image": None,
    "detections": None,
    "last_uploaded_bytes": None,
    "image_source": "upload"
}

for key, value in default_states.items():

    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">🚘 PlateVision</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Sistem Deteksi dan Pengenalan Plat Nomor Kendaraan Indonesia'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# PILIH SUMBER GAMBAR
# ==========================================

st.subheader("📷 Masukkan Gambar Kendaraan")

st.markdown(
    '<div class="section-description">'
    'Unggah gambar kendaraan untuk membaca nomor plat secara otomatis. '
    'Kamu juga bisa melewati bagian ini dan mengetik nomor plat secara manual.'
    '</div>',
    unsafe_allow_html=True
)


# ==========================================
# TOMBOL UPLOAD DAN KAMERA
# ==========================================

col_upload, col_camera = st.columns(2, gap="medium")

with col_upload:

    if st.button(
        "📁 Upload File",
        type=(
            "primary"
            if st.session_state.image_source == "upload"
            else "secondary"
        ),
        width="stretch",
        key="select_upload"
    ):

        if st.session_state.image_source != "upload":

            st.session_state.image_source = "upload"
            st.session_state.last_uploaded_bytes = None
            st.session_state.annotated_image = None
            st.session_state.detections = None

            st.rerun()


with col_camera:

    if st.button(
        "📷 Kamera",
        type=(
            "primary"
            if st.session_state.image_source == "camera"
            else "secondary"
        ),
        width="stretch",
        key="select_camera"
    ):

        if st.session_state.image_source != "camera":

            st.session_state.image_source = "camera"
            st.session_state.last_uploaded_bytes = None
            st.session_state.annotated_image = None
            st.session_state.detections = None

            st.rerun()


# ==========================================
# WIDGET SESUAI PILIHAN PENGGUNA
# ==========================================

selected_file = None

if st.session_state.image_source == "upload":

    uploaded_file = st.file_uploader(
        "Pilih gambar kendaraan",
        type=["jpg", "jpeg", "png"],
        help="Gunakan gambar kendaraan dengan plat nomor yang terlihat jelas.",
        key="vehicle_upload"
    )

    if uploaded_file is not None:
        selected_file = uploaded_file


elif st.session_state.image_source == "camera":

    camera_file = st.camera_input(
        "Ambil foto kendaraan",
        key="vehicle_camera"
    )

    if camera_file is not None:
        selected_file = camera_file


# ==========================================
# PROSES GAMBAR DAN DETEKSI OTOMATIS
# ==========================================

image = None
image_bytes = None

if selected_file is not None:

    image_bytes = selected_file.getvalue()

    file_bytes = np.frombuffer(
        image_bytes,
        np.uint8
    )

    image = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    if image is None:

        st.error("Gambar tidak dapat dibaca.")

    else:

        image_identifier = (
            st.session_state.image_source.encode("utf-8")
            + b"_"
            + image_bytes
        )

        # Proses hanya jika gambar baru dimasukkan
        if st.session_state.last_uploaded_bytes != image_identifier:

            st.session_state.last_uploaded_bytes = image_identifier

            st.session_state.annotated_image = None
            st.session_state.detections = None
            st.session_state.plate_input = ""
            st.session_state.region_result = None

            try:

                with st.spinner(
                    "Memuat model YOLO dan EasyOCR..."
                ):

                    model, reader, regions = load_services()

                with st.spinner(
                    "Mendeteksi dan membaca plat nomor secara otomatis..."
                ):

                    annotated, detections = detect_plates(
                        image,
                        model,
                        reader,
                        regions
                    )

                st.session_state.annotated_image = annotated
                st.session_state.detections = detections

                if detections:

                    detected_plate = detections[0]["plate_text"]

                    if detected_plate:

                        st.session_state.plate_input = detected_plate

                        st.success(
                            f"Plat berhasil dibaca: {detected_plate}"
                        )

                    else:

                        st.warning(
                            "Plat terdeteksi, tetapi tulisannya belum terbaca jelas."
                        )

                else:

                    st.warning(
                        "Plat nomor tidak ditemukan. "
                        "Silakan gunakan foto yang lebih jelas."
                    )

            except Exception as error:

                st.error(
                    f"Terjadi kesalahan saat membaca foto: {error}"
                )


# ==========================================
# TOMBOL BACA PLAT DARI FOTO
# ==========================================

if st.button(
    "📷 Baca Plat dari Foto",
    type="primary",
    width="stretch",
    disabled=image is None
):

    try:

        with st.spinner("Memuat model YOLO dan EasyOCR..."):

            model, reader, regions = load_services()

        with st.spinner("Mendeteksi dan membaca plat nomor..."):

            annotated, detections = detect_plates(
                image,
                model,
                reader,
                regions
            )

        st.session_state.annotated_image = annotated
        st.session_state.detections = detections

        if detections:

            detected_plate = detections[0]["plate_text"]

            if detected_plate:

                st.session_state.plate_input = detected_plate
                st.session_state.region_result = None

        st.rerun()

    except Exception as error:

        st.error(
            f"Terjadi kesalahan saat membaca foto: {error}"
        )


# ==========================================
# TAMPILAN GAMBAR
# HANYA DUA GAMBAR SETELAH DIPROSES
# ==========================================

if image is not None:

    if st.session_state.annotated_image is not None:

        st.divider()
        st.subheader("🖼️ Perbandingan Hasil Deteksi")

        col1, col2 = st.columns(2, gap="large")

        with col1:

            st.markdown(
                '<div class="image-title">Gambar Asli</div>',
                unsafe_allow_html=True
            )

            st.image(
                cv2.cvtColor(
                    image,
                    cv2.COLOR_BGR2RGB
                ),
                width="stretch"
            )

        with col2:

            st.markdown(
                '<div class="image-title">Hasil Deteksi PlateVision</div>',
                unsafe_allow_html=True
            )

            st.image(
                cv2.cvtColor(
                    st.session_state.annotated_image,
                    cv2.COLOR_BGR2RGB
                ),
                width="stretch"
            )

    else:

        st.markdown("**Pratinjau Gambar**")

        st.image(
            cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            ),
            width="stretch"
        )


# ==========================================
# FORM NOMOR PLAT
# ==========================================

st.divider()

st.subheader("📝 Nomor Plat Kendaraan")

st.markdown(
    '<div class="section-description">'
    'Masukkan nomor plat secara manual atau gunakan hasil pembacaan foto '
    'yang sudah dimasukkan otomatis ke kolom berikut.'
    '</div>',
    unsafe_allow_html=True
)

with st.form("plate_form"):

    plate_input = st.text_input(
        "Nomor Plat Kendaraan",
        key="plate_input",
        placeholder="Contoh: BD 1812 CK",
        help="Masukkan huruf depan, angka, dan seri belakang."
    )

    st.caption(
        "Ketik manual atau isi otomatis dari hasil pembacaan foto."
    )

    submit_plate = st.form_submit_button(
        "🔍 Cek Nomor Plat",
        type="primary",
        width="stretch"
    )


# ==========================================
# PROSES PENCARIAN WILAYAH
# ==========================================

if submit_plate:

    clean_plate = normalize_plate(plate_input)

    if not clean_plate:

        st.session_state.region_result = None

        st.error(
            "Silakan masukkan nomor plat terlebih dahulu."
        )

    else:

        try:

            _, _, regions = load_services()

            result = lookup_region(
                clean_plate,
                regions
            )

            if result:

                st.session_state.region_result = {
                    "plate": format_plate(clean_plate, regions),
                    "region": result
                }

            else:

                st.session_state.region_result = None

                st.warning(
                    "Nomor plat belum dapat dikenali. "
                    "Periksa kembali tulisan yang dimasukkan."
                )

        except Exception as error:

            st.session_state.region_result = None

            st.error(
                f"Gagal memproses nomor plat: {error}"
            )


# ==========================================
# HASIL INFORMASI WILAYAH
# ==========================================

if st.session_state.region_result:

    result = st.session_state.region_result
    region = result["region"]

    st.divider()
    st.subheader("📍 Informasi Wilayah Plat")

    st.success(
        f"Nomor plat berhasil diproses: {result['plate']}"
    )

    col1, col2 = st.columns(2, gap="large")

    with col1:

        st.markdown("**Provinsi**")

        st.info(region["province"])

    with col2:

        st.markdown("**Kabupaten/Kota**")

        st.info(region["city"])

    st.caption(region["note"])


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    '<div class="footer">'
    'PlateVision — Sistem Deteksi dan Pengenalan Plat Nomor Kendaraan Indonesia'
    '</div>',
    unsafe_allow_html=True
)
