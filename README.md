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
└── data/wikiart/     # Dataset directory
```

## Setup & Installation
The project requires PyTorch and pytorch-ignite for metrics.
```text
pip install torch torchvision tqdm matplotlib pytorch-ignite
```

## Usage
Dataset: Download the WikiArt dataset and place it in the data/wikiart directory
Training: Run the cells in WGAN-GP.ipynb. The notebook includes logic to resume training from the latest checkpoint
Monitoring: The generator and critic losses are logged every 100 batches, and sample image grids are saved to output_images/

## Results
Training for 50 epochs on a subset of 50,000 WikiArt images yielded:
Final FID: 0.012589
Final Inception Score: 2.159406