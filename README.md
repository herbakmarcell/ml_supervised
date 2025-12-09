# Fashion Product Classification (Supervised Learning)

## 📌 Project Overview
This project implements a **multi-modal deep learning model** to classify fashion products into categories (e.g., *Shoes, Topwear, Bags*) using the **Fashion Product Images** dataset.

It is designed to demonstrate advanced Supervised Learning techniques, including:
- **Hybrid Architecture**: Combines a Custom CNN (for images) with Embedding Layers (for metadata like Gender, Season, Usage).
- **Efficient Data Handling**: Uses **HuggingFace Streaming** to process large datasets without full download.
- **Advanced Preprocessing**: Outlier detection using Isolation Forest and on-the-fly feature engineering.
- **Optimization**: Custom training loop with Early Stopping and Hyperparameter Tuning.

## 🛠️ Installation & Setup

### Prerequisites
- Windows OS (recommended for the provided batch script)
- Python 3.8+
- CUDA-capable GPU (recommended for training performance)

### Fast Setup (Windows)
We provide a one-click setup script to handle the virtual environment and PyTorch (CUDA 13) installation.

1. Open the project folder.
2. Double-click **`setup_env.bat`**.
3. Wait for the script to finish installing dependencies.

### Manual Setup
If you prefer to set it up manually:
```bash
# 1. Create venv
python -m venv .venv
.venv\Scripts\activate

# 2. Install PyTorch Nightly (required for CUDA 13 support)
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu130

# 3. Install other requirements
pip install -r requirements.txt
```

## 🚀 How to Run

1. Activate the environment (if not already active):
   ```bash
   .venv\Scripts\activate
   ```
2. Launch Jupyter Notebook:
   ```bash
   jupyter notebook
   ```
3. Open **`Fashion_Product_Classification.ipynb`**.
4. Run all cells to start the data streaming, preprocessing, and training pipeline.

> **Note**: The training process uses over **40,000 samples** and runs for **30 epochs**. It may take some time depending on your GPU.

## 🧠 Model Architecture
The model uses a hybrid approach to maximize accuracy:
1.  **Visual Branch**: A custom **8-layer CNN** extracts features from the product images ($64 \times 64$ RGB).
2.  **Metadata Branch**: Embedding layers process categorical inputs: `Gender`, `Usage`, `Season`, `Color`, `Year`.
3.  **Numeric Features**: Incorporates derived features like `Aspect Ratio` and `RGB Mean` statistics.
4.  **Fusion Layer**: Concatenates all features before passing them to the final dense classification layers.

## 📊 Results & Artifacts
After running the notebook, the following files will be generated:
- **`confusion_matrix.png`**: Heatmap showing misclassifications across categories.
- **`train_loss_curve.png`**: Plot of Training vs. Validation Loss.
- **`train_acc_curve.png`**: Plot of Validation Accuracy over epochs.
