import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from matplotlib.patches import Ellipse
import numpy as np

# Load the data
data = pd.read_csv("data.csv")

# Select the relevant columns for clustering
features = data[["Red Meat", "White Meat", "Eggs", "Milk", "Fish", "Cereals", "Starch", "Nuts", "Fruits & Vegetables"]]

# Apply PCA for dimensionality reduction to 2D
pca = PCA(n_components=2)
reduced_data = pca.fit_transform(features)

# Apply K-Means clustering
kmeans = KMeans(n_clusters=3, random_state=42)
labels = kmeans.fit_predict(reduced_data)

# Get cluster centroids
centroids = kmeans.cluster_centers_
reduced_centroids = pca.transform(centroids)

# Plotting
plt.figure(figsize=(12, 8))
sns.set(style="white")

# Scatter plot of the data points
scatter = plt.scatter(reduced_data[:, 0], reduced_data[:, 1], c=labels, s=100, cmap='viridis', alpha=0.6, edgecolor='k')

# Draw ellipses around clusters
def draw_ellipse(position, covariance, ax=None, **kwargs):
    """Draw an ellipse with a given position and covariance."""
    ax = ax or plt.gca()
    if covariance.shape == (2, 2):
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        width, height = 2 * np.sqrt(eigenvalues)
        angle = np.degrees(np.arctan2(*eigenvectors[:, 0][::-1]))
    else:
        width, height = 2 * np.sqrt(covariance)
        angle = 0
    ellipse = Ellipse(position, width, height, angle, **kwargs)
    ax.add_patch(ellipse)

# Compute covariance for each cluster
for i in range(3):
    cluster_data = reduced_data[labels == i]
    if len(cluster_data) > 0:
        cov = np.cov(cluster_data, rowvar=False)
        draw_ellipse(np.mean(cluster_data, axis=0), cov, alpha=0.3, color=sns.color_palette('viridis')[i])

# Plot centroids
plt.scatter(reduced_centroids[:, 0], reduced_centroids[:, 1], c='black', s=200, marker='X', label='Centroids')

# Connect data points to centroids
for i in range(len(reduced_data)):
    plt.plot([reduced_data[i, 0], reduced_centroids[labels[i], 0]],
             [reduced_data[i, 1], reduced_centroids[labels[i], 1]], color='gray', alpha=0.5, linestyle='--', linewidth=0.5)

# Annotate each point with the country name
for i in range(len(data)):
    plt.text(reduced_data[i, 0], reduced_data[i, 1], data.iloc[i]["Country"], fontsize=8, ha='right')

# Labels and legend
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("Protein Consumption Clusters (K-Means with PCA)")
plt.legend(*scatter.legend_elements(), title="Clusters")
plt.grid(True)
plt.tight_layout()
plt.show()