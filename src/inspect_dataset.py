from pathlib import Path

DATASET_DIR = Path("data/raw/chest_xray")

splits = ["train", "val", "test"]
classes = ["NORMAL", "PNEUMONIA"]

total = 0

for split in splits:
    print(f"\n--- {split.upper()} ---")

    for class_name in classes:
        folder = DATASET_DIR / split / class_name

        if not folder.exists():
            print(f"ERROR: Missing {folder}")
            continue
        
        images = [
            f for f in folder.iterdir()
            if f.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ]

        count = len(images)
        total += count

        print(f"{class_name}: {count} images")

print(f"\nTOTAL IMAGES: {total}")