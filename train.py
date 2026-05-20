"""
PPE Detection - Training Script
Objects: glasses, gloves, helmet
Model: YOLOv8m (medium)
"""

from ultralytics import YOLO
import os

# Path to dataset yaml (relative to this script)
DATASET_YAML = os.path.join(os.path.dirname(__file__), "dataset", "data.yaml")

def train():
    print("=" * 50)
    print("PPE Detection - Training YOLOv8m")
    print("Classes: glasses, gloves, helmet")
    print("=" * 50)

    # Load pretrained YOLOv8 medium model
    model = YOLO("yolov8m.pt")

    # Train
    results = model.train(
        data=DATASET_YAML,
        epochs=50,
        imgsz=640,
        batch=16,
        name="ppe_detection",
        project="runs/train",
        patience=20,          # early stopping if no improvement
        optimizer="AdamW",
        lr0=0.001,
        augment=True,
        exist_ok=True,
    )

    print("\n Training complete!")
    print(f"Best weights saved to: runs/train/ppe_detection/weights/best.pt")
    print(f"Results saved to:      runs/train/ppe_detection/")

if __name__ == "__main__":
    train()