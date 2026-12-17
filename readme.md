# Blood Cell Classification (BloodMNIST CNN)

A deep learning image classification project that classifies microscopic peripheral blood cell images into 8 distinct categories using a custom Convolutional Neural Network (CNN) built with **PyTorch**. Developed as a neural network training presentation project, it demonstrates end-to-end deep learning workflows: data loading, preprocessing, CNN architecture design, training with checkpointing, and inference on unseen test images.

## Table of Contents

* [Dataset](#dataset)
* [Model Architecture](#model-architecture)
* [Training Configuration](#training-configuration)
* [Results](#results)
* [Tech Stack](#tech-stack)
* [Getting Started](#getting-started)
* [Author](#author)

## Dataset

The project uses the **BloodMNIST** dataset from the [MedMNIST](https://medmnist.com/) collection, loaded programmatically via the `medmnist` package.

* **Image Resolution:** $28 \times 28$ RGB microscopic images
* **Classes (8):** `basophil`, `eosinophil`, `erythroblast`, `immature granulocyte`, `lymphocyte`, `monocyte`, `neutrophil`, `platelet`
* **Dataset Splits:**
  * **Train:** 11,959 images
  * **Validation:** 1,712 images
  * **Test:** 3,421 images
* **Preprocessing:** Images are converted to PyTorch tensors and normalized to $[-1, 1]$ using mean `(0.5, 0.5, 0.5)` and standard deviation `(0.5, 0.5, 0.5)`.

## Model Architecture

A custom lightweight 3-block CNN with **426,376 trainable parameters**:

1. **Feature Extractor:**
   * `Conv2d(3 -> 16, kernel=3, padding=1)` $\rightarrow$ `BatchNorm2d` $\rightarrow$ `ReLU` $\rightarrow$ `MaxPool2d(2)`
   * `Conv2d(16 -> 32, kernel=3, padding=1)` $\rightarrow$ `BatchNorm2d` $\rightarrow$ `ReLU` $\rightarrow$ `MaxPool2d(2)`
   * `Conv2d(32 -> 64, kernel=3, padding=1)` $\rightarrow$ `BatchNorm2d` $\rightarrow$ `ReLU`
2. **Classifier Head:**
   * `Flatten` $\rightarrow$ `Linear(64 * 7 * 7 -> 128)` $\rightarrow$ `ReLU` $\rightarrow$ `Dropout(0.3)` $\rightarrow$ `Linear(128 -> 8)`

## Training Configuration

* **Epochs:** 10
* **Optimizer:** Adam (`lr=1e-3`, `weight_decay=1e-4`)
* **Loss Function:** Cross-Entropy Loss (`CrossEntropyLoss`)
* **Batch Size:** 128 (train), 256 (validation & test)
* **Checkpointing:** The model weights with the highest validation accuracy are automatically saved to `bloodmnist_cnn.pt`.

## Results

The model converged steadily over 10 epochs without severe overfitting:

| Metric | Score |
| :--- | :---: |
| **Final Training Loss (Epoch 10)** | 0.0970 |
| **Best Validation Loss (Epoch 10)** | 0.1841 |
| **Best Validation Accuracy (Epoch 10)** | **93.57%** |
| **Test Accuracy (3,421 unseen images)** | **92.66%** |

## Tech Stack

* **Language:** Python
* **Deep Learning:** `torch`, `torchvision`
* **Dataset:** `medmnist`
* **Data & Visualization:** `numpy`, `matplotlib`

## Getting Started

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Fejess21/blood-cell-classification-cnn.git
   cd blood-cell-classification-cnn
   ```

2. **Install the required dependencies:**
   ```bash
   pip install torch torchvision medmnist numpy matplotlib jupyter
   ```

3. **Run the notebook:**
   ```bash
   jupyter notebook bloodmnist_cnn.ipynb
   ```
   Run all cells to download the dataset automatically, train the model, and visualize learning curves and test predictions. Alternatively, you can skip training and load the pre-trained weights directly from `bloodmnist_cnn.pt`.

## Author

**Kristóf Fejes**
*Neural Network Training Presentation Project*