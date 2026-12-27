import os
from roboflow import Roboflow

api_key = os.getenv("ROBOFLOW_API_KEY")

if not api_key:
    raise ValueError("ROBOFLOW_API_KEY belum diatur!")

rf = Roboflow(api_key=api_key)

project = rf.workspace("tetsu").project(
    "plat-nomor-kendaraan-indonesia-n8vnc"
)

version = project.version(12)

dataset = version.download("yolov11")

print("Dataset berhasil diunduh!")