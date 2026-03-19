import cv2
import os
import numpy as np
import torch
from ultralytics import YOLO
from facenet_pytorch import InceptionResnetV1

# ================= CONFIG =================
CAMERA_ID = 0
CONF = 0.5
THRESHOLD = 0.7

FRAME_SKIP = 5
RECOG_INTERVAL = 15

device = "cuda" if torch.cuda.is_available() else "cpu"

# ================= PATH =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EMBEDDING_DIR = os.path.join(BASE_DIR, "embeddings3")

# 👉 sửa path nếu cần
FACE_MODEL_PATH = YOLO("yolov8n-face-lindevs.pt")
# ================= LOAD MODELS =================
face_model = YOLO(FACE_MODEL_PATH)

facenet = InceptionResnetV1(
    pretrained="vggface2"
).eval().to(device)

# ================= LOAD EMBEDDINGS =================
known_embeddings = {}
for file in os.listdir(EMBEDDING_DIR):
    if file.endswith(".npy"):
        name = file.replace(".npy", "")
        known_embeddings[name] = np.load(os.path.join(EMBEDDING_DIR, file))

print("✅ Loaded embeddings:", list(known_embeddings.keys()))

# ================= COSINE =================
def cosine(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# ================= CAMERA =================
cap = cv2.VideoCapture(CAMERA_ID)

frame_count = 0

# cache
cached_faces = []   # [(box, face_tensor)]
recognized = []     # [(box, name, score)]

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    run_detect = frame_count % FRAME_SKIP == 0
    run_recog = frame_count % RECOG_INTERVAL == 0

    h, w, _ = frame.shape

    # =================================================
    # 1️⃣ DETECT FACE (YOLO FACE)
    # =================================================
    if run_detect:
        cached_faces.clear()

        # resize để tăng FPS
        small = cv2.resize(frame, (640, 360))

        results = face_model(small, conf=CONF, verbose=False)

        for r in results:
            for box in r.boxes:
                conf = float(box.conf.item())
                if conf < CONF:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # scale lại về frame gốc
                x1 = int(x1 * w / 640)
                x2 = int(x2 * w / 640)
                y1 = int(y1 * h / 360)
                y2 = int(y2 * h / 360)

                # thêm margin cho đẹp
                margin = 10
                x1 = max(0, x1 - margin)
                y1 = max(0, y1 - margin)
                x2 = min(w, x2 + margin)
                y2 = min(h, y2 + margin)

                # filter box nhỏ
                if (x2 - x1) < 50 or (y2 - y1) < 50:
                    continue

                face = frame[y1:y2, x1:x2]

                try:
                    face = cv2.resize(face, (160, 160))
                except:
                    continue

                face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                face = torch.tensor(face).permute(2, 0, 1).float() / 255
                face = (face - 0.5) / 0.5  # normalize

                cached_faces.append(((x1, y1, x2, y2), face))

    # =================================================
    # 2️⃣ FACE RECOGNITION
    # =================================================
    if run_recog:
        recognized.clear()

        for (x1, y1, x2, y2), face in cached_faces:
            face = face.unsqueeze(0).to(device)

            with torch.no_grad():
                emb = facenet(face)[0].cpu().numpy()

            best_name = "Unknown"
            best_score = 0

            for name, emb_list in known_embeddings.items():
                for known_emb in emb_list:
                    score = cosine(emb, known_emb)
                    if score > best_score:
                        best_score = score
                        best_name = name

            if best_score < THRESHOLD:
                best_name = "Unknown"

            recognized.append((x1, y1, x2, y2, best_name, best_score))

    # =================================================
    # 3️⃣ DRAW RESULT
    # =================================================
    for (x1, y1, x2, y2, name, score) in recognized:
        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            f"{name} ({score:.2f})",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

    cv2.imshow("AI CAMERA - FINAL", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()