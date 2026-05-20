"""
PPE Detection - Live Camera Script
Detects glasses, gloves and helmets in real time via webcam.
Press Q to quit.
"""

import cv2
from ultralytics import YOLO
import os

WEIGHTS = os.path.join(os.path.dirname(__file__),"runs_ZUIEV_ILLIA_2026", "detect", "runs", "train", "ppe_detection", "weights", "best.pt")

# Colors per class (BGR)
CLASS_COLORS = {
    "glasses": (0, 255, 0),    # green
    "gloves":  (255, 128, 0),  # orange
    "helmet":  (0, 0, 255),    # red
}

def run_camera():
    print("=" * 50)
    print("PPE Detection - Live Camera")
    print("Press Q to quit")
    print("=" * 50)

    if not os.path.exists(WEIGHTS):
        print(f"[ERROR] Weights not found: {WEIGHTS}")
        print("Please run train.py first!")
        return

    model = YOLO(WEIGHTS)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[ERROR] Cannot open webcam! Check if camera is connected.")
        return

    print("Camera opened. Starting detection...")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Cannot read frame from camera.")
            break

        # Run inference
        results = model.predict(frame, conf=0.4, verbose=False)

        # Draw detections manually with custom colors
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                class_name = model.names[cls_id]
                color = CLASS_COLORS.get(class_name, (255, 255, 255))

                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                # Draw label background
                label = f"{class_name} {conf:.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)

                # Draw label text
                cv2.putText(frame, label, (x1 + 2, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # FPS counter (optional info)
        cv2.putText(frame, "PPE Detector | Press Q to quit",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

        cv2.imshow("PPE Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Quitting...")
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_camera()
