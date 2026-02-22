# Encoder Explorer

An interactive Streamlit app for training and visualising Autoencoders and Variational Autoencoders (VAEs) on image datasets.

## Models

| Model | Dataset | Loss |
|---|---|---|
| Autoencoder | FashionMNIST | MSE |
| VAE | MNIST | BCE + KL divergence |

Both models operate on flattened 28×28 images (784-dim vectors).

**Autoencoder** — `autoencoder.py`
```
784 → 256 → 128 → latent → 128 → 256 → 784
```

**VAE** — `variation_autoencoder.py`
```
784 → 256 → μ / log σ²
               ↓ reparameterise → z → 256 → 784
```

## Running locally

```bash
pip install streamlit torch torchvision matplotlib
streamlit run main.py
```

Datasets are downloaded automatically to `./data/` on first run.

## App features

- Choose model, epochs, latent dimension, and batch size from the sidebar
- Training loss chart after each run
- Side-by-side original vs reconstructed image grid
- VAE only: generate new samples by sampling z ~ N(0, I)
