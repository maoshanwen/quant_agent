import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm, laplace, cauchy

# Define the range of values
x = np.linspace(-20, 20, 1000)

# Calculate the CDFs for each distribution
cdf_normal = norm.cdf(x)
cdf_laplace = laplace.cdf(x)
cdf_cauchy = cauchy.cdf(x)

# Create a grid of subplots
fig, axs = plt.subplots(3, 2, figsize=(12, 8))
axs = np.array(axs).flatten()

# Plot each distribution in the subplots
for ax in axs:
    ax.plot(x, cdf_normal, label='Normal', color='blue')
    ax.plot(x, cdf_laplace, label='Laplace', color='green')
    ax.plot(x, cdf_cauchy, label='Cauchy', color='red')
    ax.set_xlabel('x')
    ax.set_ylabel('CDF')
    ax.set_title('CDFs of Normal, Laplace, and Cauchy Distributions')
    ax.legend()
    ax.grid(True)

# Adjust the y-axis scaling for the first two rows
for i in range(2):
    axs[i * 2 + 1].set_yscale('logit')
    axs[i * 2 + 1].set_ylim(0.01, 0.99)
    axs[i * 2 + 1].set_xlim(-20, 20)

# Adjust the y-axis scaling for the third row
axs[3].set_yscale('linear')
axs[3].set_ylim(0.01, 0.99)
axs[3].set_xlim(-20, 20)

# Adjust the y-axis limits for the first two rows
for i in range(2):
    axs[i * 2 + 1].set_ylim(0.01, 0.99)
    axs[i * 2 + 1].set_xlim(-20, 20)

# Adjust the y-axis limits for the third row
axs[3].set_ylim(0.01, 0.99)
axs[3].set_xlim(-20, 20)

# Adjust the x and y limits for the first two rows
for i in range(2):
    axs[i * 2 + 1].set_xlim(-20, 20)
    axs[i * 2 + 1].set_ylim(0.01, 0.99)

# Adjust the x and y limits for the third row
axs[3].set_xlim(-20,  20)
axs[3].set_ylim(0.01, 0.99)

# Adjust the layout to ensure all subplots are displayed neatly
fig.tight_layout()
fig.subplots_adjust(hspace=0.5, wspace=0.5)

# Show the complete figure
plt.show()