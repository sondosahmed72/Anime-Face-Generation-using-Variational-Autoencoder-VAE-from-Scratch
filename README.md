# 🎨 Anime Face Generation using Variational Autoencoder (VAE) from Scratch

This project implements a **Variational Autoencoder (VAE)** from scratch using **TensorFlow** to generate **anime-style faces**.  
The model is trained on the **[Anime Face Dataset](https://www.kaggle.com/datasets/splcher/animefacedataset)** using a fully custom training loop with `tf.GradientTape`.

---

## 🧠 Overview

A **Variational Autoencoder (VAE)** is a deep generative model that learns to represent data in a latent space and generate new, realistic samples by decoding from that space.

In this project:
- The **encoder** learns to map anime faces to a latent distribution (mean and log-variance).  
- The **decoder** reconstructs and generates new faces from sampled latent vectors.  
- The **training** is done manually — no `model.fit()` used.

---

## 🚀 Features

- Train a Variational Autoencoder (VAE) from scratch using TensorFlow  
- Generate synthetic anime-style faces  
- Custom training loop with `tf.GradientTape`  
- Manual computation of KL Divergence and reconstruction loss  
- Save and visualize generated faces every few epochs  

---

## 🧩 Dataset

**Dataset:** [Anime Face Dataset on Kaggle](https://www.kaggle.com/datasets/splcher/animefacedataset)  
You can download it directly with:
```python
import opendatasets as od
od.download("https://www.kaggle.com/datasets/splcher/animefacedataset")
