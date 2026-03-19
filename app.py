import cv2
import os
import numpy as np
import torch
from ultralytics import YOLO
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image

# ================= CONFIG =================
CAMERA_ID = 0
CONF = 0.25
THRESHOLD = 0.7

FRAME_SKIP = 3        # YOLO + MTCNN mỗi 3 frame
RECOG_INTERVAL = 15   # FaceNet mỗi 15 frame

device = "cuda" if torch.cuda.is_available() else "cpu"

# ================= PATH =================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMBEDDING_DIR = os.path.join(BASE_DIR, "embeddings3")

# ================= LOAD MODELS =================
yolo = YOLO("face/yolov8n.pt")

mtcnn = MTCNN(
    image_size=160,
    margin=20,
    keep_all=True,
    device=device
)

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
cached_person_boxes = []
cached_face_boxes = []
cached_faces = []
cached_name = "Unknown"
cached_score = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    run_detect = frame_count % FRAME_SKIP == 0
    run_recog = frame_count % RECOG_INTERVAL == 0

    # =================================================
    # 1️⃣ YOLO + MTCNN (SKIP FRAME)
    # =================================================
    if run_detect:
        cached_person_boxes.clear()
        cached_face_boxes.clear()
        cached_faces.clear()

        # YOLO detect person
        results = yolo(frame, conf=CONF, verbose=False)
        for r in results:
            for box in r.boxes:
                if int(box.cls.item()) == 0:  # person
                    px1, py1, px2, py2 = map(int, box.xyxy[0])
                    cached_person_boxes.append((px1, py1, px2, py2))

        # MTCNN detect face
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        face_boxes, _ = mtcnn.detect(pil_img)
        faces = mtcnn(pil_img) if face_boxes is not None else None

        if face_boxes is not None and faces is not None:
            for i, fb in enumerate(face_boxes):
                cached_face_boxes.append(tuple(map(int, fb)))
                cached_faces.append(faces[i])

    # =================================================
    # 2️⃣ FACE RECOGNITION (INTERVAL)
    # =================================================
    if run_recog:
        cached_name = "Unknown"
        cached_score = 0

        for (fx1, fy1, fx2, fy2), face in zip(cached_face_boxes, cached_faces):
            face = face.unsqueeze(0).to(device)

            with torch.no_grad():
                emb = facenet(face)[0].cpu().numpy()

            for name, emb_list in known_embeddings.items():
                for known_emb in emb_list:
                    score = cosine(emb, known_emb)
                    if score > cached_score:
                        cached_score = score
                        cached_name = name

        if cached_score < THRESHOLD:
            cached_name = "Unknown"

    # =================================================
    # 3️⃣ DRAW PERSON BOX + NAME
    # =================================================
    color = (0, 255, 0) if cached_name != "Unknown" else (0, 0, 255)

    for (px1, py1, px2, py2) in cached_person_boxes:
        cv2.rectangle(frame, (px1, py1), (px2, py2), color, 2)
        cv2.putText(
            frame,
            f"{cached_name} ({cached_score:.2f})",
            (px1, py1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    cv2.imshow("YOLO PERSON + FACE RECOGNITION (OPTIMIZED)", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
