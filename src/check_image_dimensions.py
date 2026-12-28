
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"

datasets = {
    "Training": "train_grouped.csv",
    "Validation": "validation_grouped.csv",
    "Test": "test_original.csv"
}

for dataset_name, csv_name in datasets.items():
    df = pd.read_csv(DATA_DIR / csv_name)

    brightness_values = []

    for filepath in df["filepath"]:
        image_path = PROJECT_DIR / filepath

        with Image.open(image_path) as img:
            grayscale = img.convert("L")
            pixels = np.asarray(grayscale)
            brightness_values.append(pixels.std())

    print(f"\n========== {dataset_name} ==========")
    print("Average contrast:", round(np.mean(brightness_values), 2))
    print("Minimum contrast:", round(np.min(brightness_values), 2))
    print("Maximum contrast:", round(np.max(brightness_values), 2))
