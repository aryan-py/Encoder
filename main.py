import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from autoencoder import AutoEncoder
from variation_autoencoder import VAE, vae_loss

device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
transform = transforms.Compose([transforms.ToTensor()])


def train(model_choice, epochs, latent_dim, batch_size):
    is_vae  = model_choice == "VAE"
    Dataset = datasets.MNIST if is_vae else datasets.FashionMNIST
    loader  = DataLoader(
        Dataset(root="./data", train=True, download=True, transform=transform),
        batch_size=batch_size, shuffle=True,
    )
    model     = (VAE(latent_dim=latent_dim) if is_vae else AutoEncoder(latent_dim=latent_dim)).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    losses, bar = [], st.progress(0, text="Training…")

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0
        for x, _ in loader:
            x = x.view(-1, 784).to(device)
            optimizer.zero_grad()
            if is_vae:
                recon, mu, logvar = model(x)
                loss = vae_loss(recon, x, mu, logvar)
            else:
                loss = criterion(model(x), x)
            loss.backward()
            optimizer.step()
            total += loss.item()
        avg = total / (len(loader.dataset) if is_vae else len(loader))
        losses.append(avg)
        bar.progress(epoch / epochs, text=f"Epoch {epoch}/{epochs} — loss: {avg:.4f}")

    bar.empty()
    model.eval()
    return model, losses, loader


def plot_loss(losses):
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(range(1, len(losses) + 1), losses, marker="o", markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss")
    plt.tight_layout()
    return fig


def plot_reconstructions(model, loader, is_vae, n=8):
    model.eval()
    with torch.no_grad():
        x, _ = next(iter(loader))
        x = x.view(-1, 784).to(device)
        x_recon = model(x)[0] if is_vae else model(x)
    fig, axes = plt.subplots(2, n, figsize=(n * 1.4, 3), squeeze=False)
    for i in range(n):
        axes[0, i].imshow(x[i].cpu().view(28, 28),      cmap="gray"); axes[0, i].axis("off")
        axes[1, i].imshow(x_recon[i].cpu().view(28, 28), cmap="gray"); axes[1, i].axis("off")
    axes[0, 0].set_ylabel("Original", fontsize=8)
    axes[1, 0].set_ylabel("Recon",    fontsize=8)
    plt.tight_layout()
    return fig


def plot_samples(model, latent_dim, n=8):
    cols = 4
    rows = -(-n // cols)
    with torch.no_grad():
        samples = model.decode(torch.randn(n, latent_dim).to(device)).cpu()
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.6), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.imshow(samples[i].view(28, 28), cmap="gray"); ax.axis("off")
    plt.tight_layout()
    return fig


# ── UI ───────────────────────────────────────────────────────────────────────────

st.set_page_config(page_title="Encoder Explorer", layout="centered")
st.title("Encoder Explorer")

with st.sidebar:
    model_choice = st.radio("Model", ["Autoencoder", "VAE"])
    epochs     = st.slider("Epochs",     1, 20,  5 if model_choice == "Autoencoder" else 10)
    latent_dim = st.slider("Latent Dim", 2, 128, 32 if model_choice == "Autoencoder" else 64)
    batch_size = st.select_slider("Batch Size", [32, 64, 128, 256], value=128)
    train_btn  = st.button("Train", type="primary", use_container_width=True)

if st.session_state.get("last_model") != model_choice:
    st.session_state.clear()
    st.session_state.last_model = model_choice

if train_btn:
    model, losses, loader = train(model_choice, epochs, latent_dim, batch_size)
    st.session_state.model      = model
    st.session_state.losses     = losses
    st.session_state.loader     = loader
    st.session_state.latent_dim = latent_dim
    st.success("Training complete!")

if "model" in st.session_state:
    model      = st.session_state.model
    losses     = st.session_state.losses
    loader     = st.session_state.loader
    latent_dim = st.session_state.latent_dim

    st.subheader("Training Loss")
    st.pyplot(plot_loss(losses), use_container_width=True)

    st.subheader("Reconstructions")
    st.pyplot(plot_reconstructions(model, loader, model_choice == "VAE"), use_container_width=True)

    if model_choice == "VAE":
        st.subheader("Generate from Prior  z ~ N(0, I)")
        n_samples = st.slider("Samples", 4, 16, 8, step=4)
        if st.button("Generate"):
            fig = plot_samples(model, latent_dim, n=n_samples)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
else:
    st.info("Configure the model in the sidebar and press **Train** to begin.")
