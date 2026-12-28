
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"

validation = pd.read_csv(DATA_DIR / "validation_grouped.csv")
test = pd.read_csv(DATA_DIR / "test_original.csv")

datasets = [
    ("Validation", validation, "NORMAL"),
    ("Test", test, "NORMAL"),
    ("Validation", validation, "PNEUMONIA"),
    ("Test", test, "PNEUMONIA")
]

fig, axes = plt.subplots(4, 4, figsize=(12, 12))

for row, (dataset_name, df, label) in enumerate(datasets):
    samples = df[df["label"] == label].sample(
        n=4, random_state=42
    )

    for col, (_, sample) in enumerate(samples.iterrows()):
        image_path = PROJECT_DIR / sample["filepath"]

        with Image.open(image_path) as img:
            axes[row, col].imshow(img.convert("L"), cmap="gray")

        axes[row, col].axis("off")

        if col == 0:
            axes[row, col].set_ylabel(
                f"{dataset_name}\n{label}",
                fontsize=11
            )

plt.suptitle(
    "Visual Comparison: Validation vs Test X-rays",
    fontsize=15
)

plt.tight_layout()

output = PROJECT_DIR / "results" / "xray_comparison.png"
output.parent.mkdir(exist_ok=True)
plt.savefig(output, dpi=200)
plt.show()

print(f"Chart saved to: {output}")
