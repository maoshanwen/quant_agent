import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, laplace, cauchy

# Generate a high-resolution range of values
x = np.linspace(-20, 20, 10000)

# Calculate CDFs for each distribution
cdf_norm = norm.cdf(x)
cdf_laplace = laplace.cdf(x)
cdf_cauchy = cauchy.cdf(x)

# Create a figure with a 3x2 grid of subplots
fig, axes = plt.subplots(3, 2, figsize=(12, 15))
axes = axes.flatten()

# Define subplot titles and y-axis scaling
subplot_titles = [
    ('Normal', 'logit'),
    ('Laplacian', 'logit'),
    ('Cauchy', 'logit'),
    ('Normal', 'linear'),
    ('Laplacian', 'linear'),
    ('Cauchy', 'linear')
]

# Plot each distribution in the subplots
for i, (dist_name, scale_type) in enumerate(subplot_titles):
    ax = axes[i]
    ax.plot(x, cdf_norm, label='Normal')
    ax.plot(x, cdf_laplace, label='Laplacian')
    ax.plot(x, cdf_cauchy, label='Cauchy')
    ax.set_title(dist_name + ' CDF')
    ax.grid(True)
    ax.legend()

    if scale_type == 'logit':
        # Apply logit scaling to y-axis
        ax.set_yscale('logit')
        ax.set_ylim(1e-6, 1.0)
    else:
        # Linear scaling
        ax.set_ylim(0, 1)

    # Adjust x and y limits for specific focus
    if i == 0 or i == 1 or i == 2:
        ax.set_xlim(-5, 5)
    else:
        ax.set_xlim(-20, 20)

# Adjust layout to prevent overlap
plt.tight_layout()
plt.show()