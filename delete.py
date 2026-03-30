import os
import random

dataset_path = r"H:\train_using_GPU\train"
TARGET = 3100

for emotion in os.listdir(dataset_path):
    folder = os.path.join(dataset_path, emotion)

    if not os.path.isdir(folder):
        continue

    images = os.listdir(folder)

    print(f"\nProcessing {emotion} → {len(images)} images")

    if len(images) > TARGET:
        # randomly select images to delete
        to_delete = random.sample(images, len(images) - TARGET)

        for img in to_delete:
            os.remove(os.path.join(folder, img))

        print(f"✅ Reduced to {TARGET}")
    else:
        print(f"⚠️ Already <= {TARGET}, skipped")