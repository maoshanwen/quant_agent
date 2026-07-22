import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import matplotlib.transforms as transforms

# Set the figure size
plt.figure(figsize=(6, 6))

# Generate correlated data
np.random.seed(42)
n = 700
mean = [0, 0]
cov = [[0.6, 0.85], [-0.3, 0.25]]
data = np.random.multivariate_normal(mean, cov, n)

# Plot scatter
plt.scatter(data[:, 0], data[:, 1], alpha=0.6, label='Data Points')

# Add vertical and horizontal lines through the dataset
plt.axvline(x=np.mean(data[:, 0]), color='grey', linestyle='--', alpha=0.5)
plt.axhline(y=np.mean(data[:, 1]), color='grey', linestyle='--', alpha=0.5)

# Function to draw confidence ellipses
def confidence_ellipse(mean, cov, ax, n_std=1, **kwargs):
    pearson = cov[0, 1]/np.sqrt(cov[0, 0] * cov[1, 1])
    ell_radius_x = np.sqrt(1 + pearson) * n_std * np.sqrt(cov[0, 0])
    ell_radius_y = np.sqrt(1 - pearson) * n_std * np.sqrt(cov[1, 1])
    ellipse = Ellipse((0, 0), width=ell_radius_x * 2, height=ell_radius_y * 2,
                      facecolor='none', **kwargs)
    transform = transforms.Affine2D().rotate_deg(np.degrees(np.arctan2(cov[1, 0], cov[0, 0]))) + ax.transData
    ellipse.set_transform(transform)
    ax.add_patch(ellipse)

# Draw confidence ellipses
confidence_ellipse(mean, cov, plt.gca(), n_std=1, edgecolor='firebrick', label='$1\sigma$')
confidence_ellipse(mean, cov, plt.gca(), n_std=2, edgecolor='fuchsia', linestyle='--', label='$2\sigma$')
confidence_ellipse(mean, cov, plt.gca(), n_std=3, edgecolor='blue', linestyle=':', label='$3\sigma$')

# Highlight the specific point (1, 1)
plt.scatter(1, 1, color='red', zorder=5, label='Highlighted Point (1, 1)')

# Title and legend
plt.title('Different standard deviations')
plt.legend()

# Show the plot
plt.xlabel('X-axis')
plt.ylabel('Y-axis')
plt.grid(True)
plt.axis('equal')
plt.show()