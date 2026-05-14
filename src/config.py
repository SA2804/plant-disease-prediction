from pathlib import Path

BASE_DIR = Path.home() / "Desktop"
DATA_DIR = BASE_DIR / "plantVillage_dataset" / "PlantVillage"
MODELS_DIR = BASE_DIR / "plant_disease_DL" / "models"

IMG_SIZE = (160, 160)
BATCH_SIZE = 32
SEED = 42
INITIAL_EPOCHS = 15
FINE_TUNE_EPOCHS = 5
LEARNING_RATE = 1e-3
FINE_TUNE_LR = 1e-5