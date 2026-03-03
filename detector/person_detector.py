from ultralytics import YOLO

class PersonDetector:
    def __init__(self):
        self.model = YOLO("models/yolo/yolov8n.pt")

    def detect(self, frame):
        results = self.model(frame, verbose=False)
        persons = []

        for box in results[0].boxes:
            if int(box.cls[0]) == 0:
                persons.append(box.xyxy[0].cpu().numpy().astype(int))

        return persons
