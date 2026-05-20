# PPE Detection — YOLOv8m

Real-time detection of Personal Protective Equipment using a custom-trained YOLOv8m model.  
Detects **glasses**, **gloves**, and **helmets** via webcam.

> Coursework project — Technical University of Košice, 2026.  
> Dataset collected and annotated manually using Roboflow.

---

## Results

| Metric           | Value      |
|------------------|------------|
| mAP@0.5          | **0.965**  |
| mAP@0.5:0.95     | ~0.68      |
| F1 (all classes) | **0.91** @ conf 0.718 |
| Precision (peak) | 1.00       |
| Recall (peak)    | 1.00       |

**Per-class mAP@0.5:**

| Class   | mAP@0.5 |
|---------|---------|
| glasses | 0.916   |
| gloves  | 0.991   |
| helmet  | 0.986   |

---

## Training Curves

![Results](assets/results.png)

## Precision-Recall Curve

![PR Curve](assets/BoxPR_curve.png)

## Confusion Matrix

![Confusion Matrix](assets/confusion_matrix_normalized.png)

---

## Dataset

- **150 photos** collected and photographed manually
- **Annotated by hand** using [Roboflow](https://roboflow.com)
- **Split:** 102 train / 41 val / 7 test
- **Classes:** `glasses`, `gloves`, `helmet`
- **License:** CC BY 4.0

| Class   | Instances |
|---------|-----------|
| glasses | 46        |
| gloves  | 69        |
| helmet  | 51        |

---

## Model

| Parameter    | Value                              |
|--------------|------------------------------------|
| Architecture | YOLOv8m                            |
| Epochs       | 50                                 |
| Image size   | 640×640                            |
| Batch size   | 16                                 |
| Optimizer    | AdamW, lr=0.001                    |
| Augmentation | Mosaic, RandAugment, flips, HSV    |

---

## Project Structure

```
ppe-detection/
├── dataset/
│   ├── train/
│   ├── valid/
│   ├── test/
│   └── data.yaml
├── assets/
│   ├── results.png
│   ├── BoxPR_curve.png
│   ├── BoxF1_curve.png
│   ├── BoxP_curve.png
│   ├── BoxR_curve.png
│   ├── confusion_matrix.png
│   └── confusion_matrix_normalized.png
├── train.py           # Step 1: Train the model
├── detect_test.py     # Step 2: Run on test images
├── camera.py          # Step 3: Live webcam detection
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Usage

### Step 1 — Train
```bash
python train.py
```
Best weights saved to `runs/train/ppe_detection/weights/best.pt`

### Step 2 — Test on images
```bash
python detect_test.py
```
Annotated results saved to `runs/detect/test_results/`

### Step 3 — Live webcam detection
```bash
python camera.py
```
Press **Q** to quit.  
Color coding: 🟢 glasses · 🟠 gloves · 🔴 helmet

---

## Stack

`Python` · `YOLOv8m` · `OpenCV` · `Ultralytics` · `Roboflow`
