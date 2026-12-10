# Animal Image Classification: Autoencoder-based Representation Learning & Transfer Learning

## 📌 Overview

This project explores the application of **Unsupervised Representation Learning** and **Transfer Learning** for image classification. The primary challenge addressed here is the classification of animal images using a limited amount of labeled data.

Instead of training a model directly on the classification task, the pipeline first trains a Convolutional Autoencoder on a large, unlabeled dataset to learn meaningful visual features (Representation Learning). The pre-trained encoder is then frozen and used as a feature extractor, transferring its knowledge to train a Multi-Layer Perceptron (MLP) classifier on a smaller, labeled dataset.

## 🛠️ Technologies & Frameworks

- **Language:** Python 3
- **Deep Learning Framework:** TensorFlow 2.19.0 / Keras API
- **Data Processing & Evaluation:** NumPy, Scikit-learn, Matplotlib
- **Hardware:** Trained using dual physical GPUs
- **Reproducibility:** Random seeds for Python, NumPy, and TensorFlow are locked at `42` to ensure reproducible results.

## 📊 Datasets

The project utilizes two distinct datasets:

1. **Pre-training Dataset (Autoencoder):**
   - `animal-image-dataset-90-different-animals`
   - Contains 5,400 unlabeled images across 90 different classes.
   - Used to train the autoencoder to understand general visual features (textures, edges, shapes).
2. **Classification Dataset (Classifier):**
   - `animals10/raw-img`
   - Contains 10,000 labeled images across 10 classes (Butterfly, Cat, Chicken, Cow, Dog, Elephant, Horse, Sheep, Spider, Squirrel).
   - Data Split: **64%** Training (6,400), **16%** Validation (1,600), **20%** Test (2,000).
   - _Note: Italian class names were translated to English during preprocessing._

## 🧠 Model Architecture

### 1. Convolutional Autoencoder

- **Encoder:** 4 Convolutional blocks (64, 128, 256, 512 filters) with ReLU activation, Batch Normalization, and MaxPooling. The output is flattened into a **256-dimensional latent space vector**.
- **Decoder:** Reshapes the 256-dim vector and uses 4 `Conv2DTranspose` layers to reconstruct the original 128x128x3 image.
- **Training:** Optimizer `Adam` (LR=0.001), Loss function `MSE`. Implemented `EarlyStopping` and `ReduceLROnPlateau` for optimal convergence. Trained for 100 epochs (Final Val Loss: ~0.0110).

### 2. MLP Classifier

- The Encoder from the autoencoder is separated, and its weights are **frozen** (non-trainable).
- All 10,000 images from the classification dataset are passed through the encoder to extract 256-dimensional feature vectors.
- A Multi-Layer Perceptron (MLP) is designed with 4 hidden layers (1024, 512, 256, 128 neurons), utilizing Batch Normalization and high Dropout rates (0.3 - 0.4) to prevent overfitting on the extracted features.
- Output layer: 10 neurons with `Softmax` activation.

## 📈 Results & Evaluation

- **Test Accuracy:** **51.15%** (Meeting the project's baseline target of >50%).
- **Test Loss:** 1.9401

### Performance Analysis (Confusion Matrix Insights):

- **Best Performance:** The model performed best on `Butterfly` (F1-score: 0.67) and `Spider` (F1-score: 0.63), likely due to their unique geometric forms and distinct textures.
- **Weakest Performance:** The model struggled with `Dog` and `Cow` (F1-score: 0.33 and 0.43). This is primarily attributed to diverse dog breeds, background bias, and morphological similarities between cows and horses in the dataset.

## 🚀 How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/FARTASH-421/FInal-Project-Machine-Learning--LLM-
   ```
