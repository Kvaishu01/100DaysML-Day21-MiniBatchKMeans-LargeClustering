
# ---

# # Day 21 — MiniBatch KMeans — Cluster large datasets
# **Repo name:** `100DaysML-Day21-MiniBatchKMeans-LargeClustering`

# ### File — `MiniBatchKMeans_LargeApp.py`
# ```python
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.cluster import MiniBatchKMeans
import matplotlib.pyplot as plt

st.set_page_config(page_title="MiniBatchKMeans - Large Clustering", layout="wide")
st.title("📦 Day 21 — MiniBatch KMeans: Cluster Large Datasets")

# controls
n_samples = st.slider("Number of samples", 5000, 100000, 30000, step=5000)
n_clusters = st.slider("Number of clusters", 2, 12, 6)
batch_size = st.slider("MiniBatch size", 100, 2000, 1000)

@st.cache_data
def gen_data(n_samples, n_clusters, seed=42):
    X, _ = make_blobs(n_samples=n_samples, centers=n_clusters, cluster_std=1.2, random_state=seed)
    return X

X = gen_data(n_samples, n_clusters)
st.write("Dataset preview:")
st.dataframe(pd.DataFrame(X).sample(5))

# fit MiniBatchKMeans
mbk = MiniBatchKMeans(n_clusters=n_clusters, batch_size=batch_size, random_state=42)
mbk.fit(X)
labels = mbk.predict(X)
centers = mbk.cluster_centers_

st.write(f"Fitted MiniBatchKMeans on {n_samples} points — cluster inertia: {mbk.inertia_:.2f}")

# plot (sample points to speed)
sample_idx = np.random.choice(len(X), min(3000, len(X)), replace=False)
fig, ax = plt.subplots(figsize=(8,6))
ax.scatter(X[sample_idx,0], X[sample_idx,1], c=labels[sample_idx], s=6, cmap="tab10")
ax.scatter(centers[:,0], centers[:,1], c="black", s=120, marker="X")
ax.set_title("MiniBatchKMeans clustering (sampled points)")
st.pyplot(fig)

st.success("✅ MiniBatchKMeans completed — suitable for large-scale clustering")
