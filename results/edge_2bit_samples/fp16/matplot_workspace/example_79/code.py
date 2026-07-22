import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.patches import Ellipse
from sklearn.decomposition import PCA
from scipy.stats import chi2

# Load the data
data = pd.read_csv("data.csv")

# Extract the relevant columns
X = data[["Petal Length(cm)", "Petal Width(cm)", "Sepal Length(cm)"]]
y = data["Species"]

# Function to compute confidence ellipses
def confidence_ellipse(x, y, ax, n_std=3.0, facecolor='none', **kwargs):
    if x.size != y.size:
        raise ValueError("x and y must be the same size")
    
    cov = np.cov(x, y)
    pearson = cov[0, 1]/np.sqrt(cov[0, 0] * cov[1, 1])
    ell_radius_x = np.sqrt(1 + pearson) * np.sqrt(2) * n_std
    ell_radius_y = np.sqrt(1 - pearson) * np.sqrt(2) * n_std
    angle = np.arctan2(cov[1, 0], cov[0, 0])

    ellipse = Ellipse((np.mean(x), np.mean(y)),
                      width=ell_radius_x * 2, height=ell_radius_y * 2,
                      angle=180 * angle / np.pi, facecolor=facecolor, **kwargs)
    
    ax.add_patch(ellipse)
    return ellipse

# Create a 3D plot
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# Define a color map for species
species_list = data["Species"].unique()
colors = plt.cm.tab10(np.linspace(0, 1, len(species_list)))

# Plot scatter points and confidence ellipses for each species
for i, species in enumerate(species_list):
    subset = data[data["Species"] == species]
    x = subset["Petal Length(cm)"]
    y = subset["Petal Width(cm)"]
    z = subset["Sepal Length(cm)"]
    
    # Scatter plot
    ax.scatter(x, y, z, c=colors[i], label=species, alpha=0.7)
    
    # Project data onto 2D planes for confidence ellipses
    # XY-plane (Petal Length vs Petal Width)
    confidence_ellipse(x, y, ax, n_std=2, facecolor=colors[i], alpha=0.3)
    # XZ-plane (Petal Length vs Sepal Length)
    confidence_ellipse(x, z, ax, n_std=2, facecolor=colors[i], alpha=0.3)
    # YZ-plane (Petal Width vs Sepal Length)
    confidence_ellipse(y, z, ax, n_std=2, facecolor=colors[i], alpha=0.3)

# Set labels
ax.set_xlabel('Petal Length (cm)')
ax.set_ylabel('Petal Width (cm)')
ax.set_zlabel('Sepal Length (cm)')

# Add legend
ax.legend()

# Show plot
plt.title("3D Scatter Plot with 95% Confidence Ellipses")
plt.show()