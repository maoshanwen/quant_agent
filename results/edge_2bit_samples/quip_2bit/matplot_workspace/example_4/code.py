import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import matplotlib.transforms as transforms

def confidence_ellipse(x, y, ax, n_std=1, facecolor='none', **kwargs):
    if x.size != y.size:
        raise ValueError("x and y must be the same size")

    cov = np.cov(x, y)
    pearson = cov[0, 1]/np.sqrt(cov[0, 0] * cov[1, 1])
    # Using a formula from https://carstenschelp.github.io/2018/05/19/ellipse.html
    ell_radius_x = np.sqrt(1 + pearson) * n_std * np.sqrt(cov[0, 0])
    ell_radius_y = np.sqrt(1 - pearson) * n_std * np.sqrt(cov[1, 1])
    angle = np.arctan2(cov[1, 0], cov[0, 0])

    ellipse = Ellipse((np.mean(x), np.mean(y)), width=ell_radius_x * 2, height=ell_radius_y * 2,
                      angle=180 * angle / np.pi, facecolor=facecolor, **kwargs)

    ax.add_patch(ellipse)

    return ellipse

# Generate correlated data
np.random.seed(42)
n = 700
mean = [4, 3.5]
cov = [[0.6, 0.85], [-0.3, 0.25]]
x, y = np.random.multivariate_normal(mean, cov, n).T

# Create the plot
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(x, y, s=10, alpha=0.6, label='Data points')

# Add vertical and horizontal lines through the mean
ax.axvline(np.mean(x), color='grey', linestyle='--', alpha=0.7)
ax.axhline(np.mean(y), color='grey', linestyle='--', alpha=0.7)

# Overlay confidence ellipses
confidence_ellipse(x, y, ax, n_std=1, edgecolor='firebrick', label='$1\sigma$')
confidence_ellipse(x, y, ax, n_std=2, edgecolor='fuchsia', linestyle='dashed', label='$2\sigma$')
confidence_ellipse(x, y, ax, n_std=3, edgecolor='blue', linestyle='dotted', label='$3\sigma$')

# Highlight the specific point (1, 1)
ax.plot(1, 1, 'ro', markersize=8, label='Highlighted Point (1, 1)')

# Set title and legend
ax.set_title('Different standard deviations')
ax.legend(loc='upper right')

# Show the plot
plt.show()