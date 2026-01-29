import os
import csv
import numpy as np
from PIL import Image

BASE_DIR = "dataset/train"
PHASES = [
    "phase1_vegetative",
    "phase2_flowering",
    "phase3_bursting",
    "phase4_harvest"
]

NUM_IMAGES_PER_PHASE = 20

os.makedirs(BASE_DIR, exist_ok=True)

health_rows = [["image_name", "is_damaged"]]

for phase in PHASES:
    phase_dir = os.path.join(BASE_DIR, phase)
    os.makedirs(phase_dir, exist_ok=True)

    for i in range(NUM_IMAGES_PER_PHASE):
        img_name = f"{phase}_{i}.jpg"
        img_path = os.path.join(phase_dir, img_name)

        # Create random image (acts as dummy crop image)
        img_array = np.random.randint(50, 200, (224, 224, 3), dtype=np.uint8)
        img = Image.fromarray(img_array)
        img.save(img_path)

        # Random health label
        is_damaged = np.random.choice([0, 1])
        health_rows.append([img_name, is_damaged])

# Save health labels CSV
os.makedirs("dataset", exist_ok=True)
with open("dataset/health_labels.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerows(health_rows)

print("✅ Dummy dataset generated successfully!")
