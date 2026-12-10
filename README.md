# Single-Image Dehazing with a Residual Attention U-Net

A PyTorch model that removes haze from a single photo, trained and evaluated on the **RESIDE-6K** benchmark.

> **Group project:** built by a team of three for the COMP6252 Deep Learning module (MSc Data Science, University of Southampton): Avantika Sangharshi, Praharsh Kavi and Shivanjali Bhilare. The project moves through three stages: a classical Dark Channel Prior (DCP) baseline, then a CNN baseline, then a Residual Attention U-Net.

![Results](dehazing_results.png)

## Results (1,000 held-out test images)

| Method | Test PSNR (dB) | Test SSIM |
|---|---|---|
| Hazy input (no processing) | 13.96 | 0.7501 |
| CNN baseline (4-layer) | 21.30 | n/a |
| **Residual Attention U-Net (this repo)** | **27.53** | **0.9451** |

That is **+13.57 dB** over the hazy input and **+6.23 dB** over the CNN baseline.
Validation PSNR rose steadily from 15.33 dB (epoch 1) to 27.83 dB (epoch 35).

## Files

| File | What it is |
|---|---|
| `COMP6252_CW2 (1).ipynb` | Full team pipeline with outputs: DCP baseline → CNN baseline → Residual Attention U-Net |
| `residual_attention_unet_dehazing.ipynb` | Stand-alone U-Net stage (training, evaluation, inference) |
| `CNN report.docx` | Short write-up of the CNN baseline |
| `results of output.txt` | CNN baseline training log and per-image test PSNR |
| `dehazing_results.png` | Results chart |

## Model

- **Residual Attention U-Net**, 17.3M trainable parameters, 4 down/up stages (base width 48)
- **Residual blocks** with GroupNorm + SiLU, which stay stable at small Colab batch sizes
- **Attention gates** on the skip connections, so the decoder focuses on the regions that need restoring
- **Residual output** (`clean = hazy + correction`), with the output layer initialised to zero so training starts from the identity

## Training

- **Loss:** `Charbonnier + 0.2 * (1 - SSIM) + 0.05 * Edge (Sobel)`, balancing pixel accuracy, structure and sharp detail
- **Optimiser:** AdamW (lr 1e-4, weight decay 1e-4), 3-epoch warmup then cosine decay, gradient clipping at 0.5
- Mixed precision (bf16/fp16), plus an **EMA of the weights** for validation and checkpointing
- 256×256 random crops with flip augmentation; 90/10 train/validation split (seed 42); 35 epochs
- Horizontal-flip test-time augmentation at evaluation

## Running it

The notebook is written for Google Colab with the dataset on Google Drive:

```
/content/drive/MyDrive/Reside6K/
  RESIDE-6K/
    train/{hazy, GT}/
    test/{hazy, GT}/
```

1. Download RESIDE-6K and place it as above (or edit `DATA_ROOT` in the notebook).
2. Open `residual_attention_unet_dehazing.ipynb` in Colab with a GPU runtime.
3. Run all cells. Checkpoints, training curves, metrics and sample outputs are saved to Drive.

To dehaze your own image after training: `dehaze_image("my_photo.jpg", save_path="out.png")`.

Requirements: `torch`, `torchvision`, `pytorch-msssim`, `numpy`, `pillow`, `matplotlib` (see `requirements.txt`).

## Credits

Group project by **Avantika Sangharshi, Praharsh Kavi and Shivanjali Bhilare**.
The CNN baseline was built by Shivanjali Bhilare. I worked on the Residual Attention U-Net stage.
The dataset is RESIDE-6K (not included here).

**Repository maintained by:** Avantika Sangharshi · [LinkedIn](https://www.linkedin.com/in/avantika-sangharshi) · [Portfolio](https://avantika-a.github.io)
