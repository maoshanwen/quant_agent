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

# Apply PCA to reduce dimensionality to 2 components
pca = PCA(n_components=2)
reduced_data = pca.fit_transform(features)

# Apply K-Means clustering with 3 clusters
kmeans = KMeans(n_clusters=3, random_state=42)
labels = kmeans.fit_predict(reduced_data)

# Get cluster centroids
centroids = kmeans.cluster_centers_
reduced_centroids = pca.transform(centroids)

# Create a DataFrame for plotting
data["Cluster"] = labels
data["PCA1"] = reduced_data[:, 0]
data["PCA2"] = reduced_data[:, 1]

# Plotting
plt.figure(figsize=(12, 8))
sns.set(style="white")

# Scatter plot of the data points
scatter = plt.scatter(data["PCA1"], data["PCA2"], c=data["Cluster"], cmap='viridis', s=100, alpha=0.6, edgecolor='k')

# Plot ellipses around clusters
def draw_ellipse(position, covariance, ax=None, **kwargs):
    """Draw an ellipse with a given position and covariance."""
    ax = ax or plt.gca()
    if covariance.shape == (2, 2):
        width, height = 2 * np.sqrt(covariance[0, 0]), 2 * np.sqrt(covariance[1, 1])
        rotation = np.degrees(np.arctan2(covariance[1, 0], covariance[0, 0]))
    else:
        width, height = 2 * covariance[0], 2 * covariance[1]
        rotation = 0
    ellipse = Ellipse(xy=position, width=width, height=height, angle=rotation, **kwargs)
    ax.add_artist(ellipse)

for i in range(3):
    cluster_data = data[data["Cluster"] == i]
    if not cluster_data.empty:
        cov = np.cov(cluster_data[["PCA1", "PCA2"]].values.T)
        draw_ellipse([np.mean(cluster_data["PCA1"]), np.mean(cluster_data["PCA2"])], cov, alpha=0.3, color=sns.color_palette('viridis')[i])

# Plot centroids
plt.scatter(reduced_centroids[:, 0], reduced_centroids[:, 1], c='black', s=200, marker='X', label='Centroids')

# Connect data points to centroids
for i in range(len(data)):
    plt.plot([data.iloc[i]["PCA1"], reduced_centroids[labels[i], 0]], 
             [data.iloc[i]["PCA2"], reduced_centroids[labels[i], 1]], 
             color='gray', alpha=0.3, linestyle='--', linewidth=0.5)

# Annotate each point with the country name
for index, row in data.iterrows():
    plt.text(row["PCA1"], row["PCA2"], row["Country"], fontsize=8, ha='right')

# Labels and title
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.title("Protein Consumption Clusters (K-Means with 3 Clusters)")
plt.legend(*scatter.legend_elements(), title="Clusters")
plt.grid(True)
plt.tight_layout()
plt.show()