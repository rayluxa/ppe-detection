"""
PPE Detection - Test Images Detection Script
Runs detection on all test images and saves results to runs/detect/
"""

from ultralytics import YOLO
import os

# Path to test images
TEST_IMAGES = os.path.join(os.path.dirname(__file__), "dataset", "test", "images")
WEIGHTS = os.path.join(os.path.dirname(__file__),"runs_ZUIEV_ILLIA_2026", "detect", "runs", "train", "ppe_detection", "weights", "best.pt")

def detect_test():
    print("=" * 50)
    print("PPE Detection - Testing on test images")
    print("=" * 50)

    if not os.path.exists(WEIGHTS):
        print(f"[ERROR] Weights not found at: {WEIGHTS}")
        print("Please run train.py first!")
        return

    model = YOLO(WEIGHTS)

    results = model.predict(
        source=TEST_IMAGES,
        save=True,
        save_txt=True,
        conf=0.25,
        project="runs/detect",
        name="test_results",
        exist_ok=True,
    )

    print(f"\n Detection complete!")
    print(f"Results saved to: runs/detect/test_results/")

    # Print per-image summary
    for r in results:
        boxes = r.boxes
        if boxes is not None and len(boxes) > 0:
            img_name = os.path.basename(r.path)
            classes = [model.names[int(c)] for c in boxes.cls]
            print(f"  {img_name}: {classes}")
        else:
            print(f"  {os.path.basename(r.path)}: no detections")

if __name__ == "__main__":
    detect_test()
