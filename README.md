# deep_learning_yolo


# Chess Piece Object Detection with YOLO26n

An end-to-end object detection project that fine-tunes a pretrained **YOLO26n (Nano)** model to detect and classify 12 distinct chess piece classes using PyTorch, Ultralytics, and Roboflow.

## Dataset
- **Source:** Chess Pieces Dataset (v3) via Roboflow Universe
- **Resolution:** 640 × 640
- **Classes (12):**
  - **Black:** `BB` (Bishop), `BK` (King), `BKN` (Knight), `BP` (Pawn), `BQ` (Queen), `BR` (Rook)
  - **White:** `WB` (Bishop), `WK` (King), `WKN` (Knight), `WP` (Pawn), `WQ` (Queen), `WR` (Rook)
- **Split (369 images total):**
  - **Train:** 304 images (82.4%)
  - **Validation:** 30 images (8.1%, 134 instances)
  - **Test:** 35 images (9.5%, 196 instances)

## Model & Training Configuration
- **Architecture:** `yolo26n.pt` (121 fused layers, 2.39M parameters, 5.4 GFLOPs)
- **Epochs:** 30
- **Batch Size:** 16
- **Optimizer:** SGD (`lr0 = 0.01`)
- **Hardware:** Google Colab — NVIDIA Tesla T4 GPU

## Results

| Metric | Validation Set | Test Set |
| :--- | :---: | :---: |
| **Precision (P)** | 0.708 | 0.796 |
| **Recall (R)** | 0.600 | 0.753 |
| **mAP@50** | **0.7179** | **0.8606** |
| **mAP@50-95** | **0.5164** | **0.6336** |

- **Best Performing Classes (Test mAP@50):** `BKN` (0.981), `BR` (0.923), `WP` (0.901)
- **Inference Speed:** ~8.6 ms/image on Tesla T4 GPU

## Repository Contents
- `deep_learning_yolo.ipynb`: Full Google Colab notebook covering dataset download, ground-truth visualization, model training, loss/PR/confusion matrix evaluation, and test inference.

## How to Run
1. Open `deep_learning_yolo.ipynb` in Google Colab and enable **T4 GPU** (`Runtime -> Change runtime type -> T4 GPU`).
2. Replace `"YOUR_API_KEY"` in the Roboflow cell with your own Roboflow API key.
3. Run all cells sequentially.
