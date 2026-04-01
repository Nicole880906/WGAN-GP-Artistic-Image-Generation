# WGAN-GP: Artistic Image Generation with WikiArt

This repository contains a PyTorch implementation of a **Wasserstein GAN with Gradient Penalty (WGAN-GP)**. The model is trained on the WikiArt dataset to synthesize new pieces of art while maintaining training stability and avoiding mode collapse.

## Project Overview
Generative Adversarial Networks often suffer from instability during training. This project utilizes the Wasserstein distance metric combined with a Gradient Penalty (GP) to enforce the Lipschitz constraint, resulting in more reliable convergence and higher-quality image generation.

## Architecture

### Generator
- **Input**: 100-dimensional latent noise vector.
- **Structure**: Series of four `ConvTranspose2d` layers with Batch Normalization and ReLU activation.
- **Output**: 3x64x64 RGB image with Tanh activation.

### Critic (Discriminator)
- **Input**: 3x64x64 RGB image.
- **Structure**: Convolutional layers with LeakyReLU and **Instance Normalization**. Instance Normalization is used instead of Batch Normalization to satisfy the requirements of the Gradient Penalty.
- **Output**: A single scalar score representing the "realness" of the image.

## Key Features
- **Gradient Penalty**: Implements a penalty on the norm of the critic's gradient with respect to its input to ensure 1-Lipschitz continuity.
- **Evaluation Metrics**: Includes automated evaluation of **FID (Fréchet Inception Distance)** and **Inception Score (IS)** using `pytorch-ignite`.
- **Training Stability**: Uses the Adam optimizer with `betas=(0.0, 0.9)` as recommended for WGAN-GP.

## Repository Structure
```text
.
├── WGAN-GP.ipynb       # Main training and evaluation notebook
├── checkpoints/        # Directory for saved model weights (.pth)
├── output_images/      # Samples generated during training
└── data/wikiart/     # Dataset directory (not included in repo)
```

## Setup & Installation
The project requires PyTorch and pytorch-ignite for metrics.
```text
pip install torch torchvision tqdm matplotlib pytorch-ignite
```

## Usage
### 1. Data Preparation
Download the **WikiArt dataset** and place the images in the following directory structure:
`data/wikiart/`

### 2. Training
Open and run the cells within `WGAN-GP.ipynb`. 
* **Resume Training**: The notebook includes built-in logic to automatically detect and load the latest checkpoint from the `checkpoints/` folder.

### 3. Monitoring
* **Logging**: Generator and Critic losses are logged to the console every **100 batches**.
* **Visuals**: Sample image grids of the synthesized art are automatically saved to the `output_images/` directory for real-time inspection.

## Results

After training the **WGAN-GP** for **50 epochs** on a subset of 50,000 WikiArt images, the model achieved the following performance metrics:

| Metric | Value |
| :--- | :--- |
| **Final FID** | 0.012589 |
| **Final Inception Score** | 2.159406 |

---