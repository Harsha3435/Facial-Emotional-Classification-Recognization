import os
import cv2
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Paths
input_folder = r"H:\train_using_GPU\train\disgust"
output_folder = r"H:\train_using_GPU\train\disgust_aug"

TARGET = 3000

os.makedirs(output_folder, exist_ok=True)

# Load images
images = []
for file in os.listdir(input_folder):
    path = os.path.join(input_folder, file)
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        continue

    img = cv2.resize(img, (64, 64))
    images.append(img)

images = np.array(images)
images = images.reshape((-1, 64, 64, 1))

print(f"Loaded {len(images)} images")

# Augmentation
datagen = ImageDataGenerator(
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2]
)

# Generate images
count = 0

for batch in datagen.flow(images, batch_size=1, save_to_dir=output_folder, save_prefix="aug", save_format="jpg"):
    count += 1
    if count >= TARGET:
        break

print(f"✅ Generated {TARGET} images in {output_folder}")