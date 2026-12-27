
from pathlib import Path
from ultralytics import YOLO

# Lokasi dataset
BASE_DIR = Path(__file__).resolve().parent
DATASET = BASE_DIR / "Plat-Nomor-Kendaraan-Indonesia-12"

# Model awal
MODEL_PATH = BASE_DIR / "backend" / "models" / "best.pt"

# Pemeriksaan file
if not DATASET.exists():
    raise FileNotFoundError(f"Dataset tidak ditemukan: {DATASET}")

if not (DATASET / "data.yaml").exists():
    raise FileNotFoundError("data.yaml tidak ditemukan!")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model awal tidak ditemukan: {MODEL_PATH}")

print("Memuat model YOLO...")
model = YOLO(str(MODEL_PATH))

print("Memulai training PlateVision...")

results = model.train(
    data=str(DATASET / "data.yaml"),
    epochs=50,
    imgsz=640,
    batch=8,
    patience=10,
    workers=0,
    project=str(BASE_DIR / "runs" / "platevision"),
    name="training_v1",
    exist_ok=True
)

print("Training selesai!")
print("Periksa hasil di:")
print(BASE_DIR / "runs" / "platevision" / "training_v1" / "weights")
