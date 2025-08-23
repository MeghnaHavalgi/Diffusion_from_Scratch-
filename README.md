# MNIST Diffusion Model from Scratch

A complete implementation of a diffusion model built from first principles, generating handwritten digits by learning to reverse the noise corruption process.

## Overview

This project implements a diffusion probabilistic model that generates MNIST handwritten digits. Instead of learning what digits look like, the model learns what noise patterns look like when they're corrupting clean images—then reverses this process to generate new samples from pure noise.

**Key Achievement:** FID score of 28.4 on MNIST generation using a from-scratch U-Net architecture.

## How It Works

Diffusion models operate on a simple but powerful principle:

1. **Forward Process:** Gradually corrupt clean images by adding Gaussian noise over T timesteps
2. **Reverse Process:** Train a neural network to predict and remove the noise at each step
3. **Generation:** Start with pure noise and iteratively denoise to reveal clean images

```
Clean Image → [Add Noise T times] → Pure Static
Pure Static → [Remove Noise T times] → Generated Image
```

## Architecture

### U-Net Structure
- **Encoder:** Downsamples from 28×28 to 7×7 with progressive channel increase
- **Bottleneck:** Dense feature representation at lowest resolution  
- **Decoder:** Upsamples back to 28×28 with skip connections preserving details
- **Time Embedding:** Sinusoidal positional encoding injected at every layer

### Model Specifications
- **Parameters:** 2.3M total
- **Input:** 28×28 grayscale images + timestep embedding
- **Output:** Predicted noise at given timestep
- **Architecture:** U-Net with GroupNorm and SiLU activations


### Dataset
- **MNIST:** 60,000 training images, 10,000 test images
- **Preprocessing:** Normalized to [-1, 1] range
- **Augmentation:** None (focusing on core algorithm understanding)



### Training Process
1. Sample random timestep t for each image in batch
2. Add noise according to predetermined schedule: `x_t = √(ᾱ_t) * x_0 + √(1-ᾱ_t) * ε`
3. Predict noise using U-Net: `ε_pred = model(x_t, t)`
4. Compute MSE loss: `loss = ||ε - ε_pred||²`
5. Backpropagate and update weights

## Results

### Quantitative Metrics
- **FID Score:** 28.4 (lower is better)
- **Training Time:** ~6 hours 

### Qualitative Assessment
- ✅ Clean, recognizable digits across all classes (0-9)
- ✅ Diverse handwriting styles and stroke patterns  
- ✅ No mode collapse or obvious artifacts
- ✅ Smooth generation process from noise to clean images





## Requirements

```
torch>=1.9.0
torchvision>=0.10.0
numpy>=1.21.0
matplotlib>=3.3.0
scipy>=1.7.0
pillow>=8.0.0
tqdm>=4.62.0
```


## Key Learnings

1. **Noise prediction is easier than image prediction:** Teaching the model to identify corruption patterns is more tractable than direct generation
2. **Iterative refinement enables control:** Each denoising step can be guided or modified for controllable generation
3. **Architecture details matter:** Skip connections, normalization choice, and time embedding design significantly impact results
4. **Patience pays off:** Diffusion models are slow but this enables high-quality, diverse outputs



## Acknowledgments

Built as part of a Generative AI course. Special thanks to my professor for emphasizing the importance of understanding fundamentals over using black-box tools.

---

*"The best way to understand cutting-edge AI isn't to use the fanciest tools—it's to build something simple from first principles."*
