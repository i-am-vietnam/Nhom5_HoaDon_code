import os

DRIVE_FOLDER_ID = os.environ.get("NHOM5_DRIVE_FOLDER_ID") or "1eYqv-HAdeMqVIAyyLKQOaT3vLUaPE2dV"

DRIVE_ROOT = os.environ.get("NHOM5_DRIVE_ROOT") or "/content/drive/MyDrive/Nhom5_HoaDon"
CODE_ROOT = "/content/Nhom5_HoaDon_code"
SEED = 42
FIELDS = ["SELLER", "ADDRESS", "TIMESTAMP", "TOTAL_COST"]
LABEL2ID = {label: index for index, label in enumerate(FIELDS)}

DATA_DIR = os.path.join(DRIVE_ROOT, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
IMAGES_PRE_DIR = os.path.join(DATA_DIR, "images_pre")
TRANSFORMS_DIR = os.path.join(DATA_DIR, "transforms")
SPLITS_DIR = os.path.join(DATA_DIR, "splits")
GT_DIR = os.path.join(DATA_DIR, "gt")
YOLO_DIR = os.path.join(DATA_DIR, "yolo")
YOLO_IMAGES_DIR = os.path.join(YOLO_DIR, "images")
YOLO_LABELS_DIR = os.path.join(YOLO_DIR, "labels")
YOLO_DATA_YAML = os.path.join(YOLO_DIR, "data.yaml")
DONUT_DIR = os.path.join(DATA_DIR, "donut")

CACHE_DIR = os.path.join(DRIVE_ROOT, "cache")
MODELS_DIR = os.path.join(DRIVE_ROOT, "models")
YOLO_MODELS_DIR = os.path.join(MODELS_DIR, "yolo")
YOLO_BEST_PATH = os.path.join(YOLO_MODELS_DIR, "best.pt")
DONUT_MODELS_DIR = os.path.join(MODELS_DIR, "donut")
DONUT_BEST_DIR = os.path.join(DONUT_MODELS_DIR, "best")  # Được tạo khi công bố checkpoint tốt nhất.
PREDS_DIR = os.path.join(DRIVE_ROOT, "preds")
RESULTS_DIR = os.path.join(DRIVE_ROOT, "results")
EXPORTS_DIR = os.path.join(DRIVE_ROOT, "exports")
SHEETS_DIR = os.path.join(DRIVE_ROOT, "sheets")
LOGS_DIR = os.path.join(DRIVE_ROOT, "logs")
RUN_LOG_PATH = os.path.join(LOGS_DIR, "run_log.md")
