import os
import cv2
import numpy as np
import torch
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1

# ===== CONFIG =====
DATASET_DIR = "data/raw3"
SAVE_DIR = "embeddings3"
os.makedirs(SAVE_DIR, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

# ===== MODELS =====
mtcnn = MTCNN(image_size=160, margin=20, device=device)
facenet = InceptionResnetV1(pretrained="vggface2").eval().to(device)

# ==================

for person_name in os.listdir(DATASET_DIR):
    person_path = os.path.join(DATASET_DIR, person_name)
    if not os.path.isdir(person_path):
        continue

    embeddings = []

    for img_name in os.listdir(person_path):
        img_path = os.path.join(person_path, img_name)

        img = Image.open(img_path).convert("RGB")
        face = mtcnn(img)

        if face is None:
            print(f"❌ Không detect được mặt: {img_name}")
            continue

        face = face.unsqueeze(0).to(device)

        with torch.no_grad():
            emb = facenet(face)
            embeddings.append(emb.cpu().numpy())

    if embeddings:
        embeddings = np.vstack(embeddings)
        save_path = os.path.join(SAVE_DIR, f"{person_name}.npy")
        np.save(save_path, embeddings)
        print(f"✅ Lưu embedding cho {person_name}: {save_path}")

print("🎉 Hoàn thành tạo embedding!")
