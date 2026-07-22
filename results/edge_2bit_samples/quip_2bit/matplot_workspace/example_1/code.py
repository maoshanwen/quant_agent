import numpy as np
import matplotlib.pyplot as plt

# Set random seed for reproducibility
np.random.seed(42)

# Generate random data
data = np.random.randn(100, 6)  # 100 samples, 6 features

# Create a figure with 2 rows and 3 columns of subplots
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Boxplot Examples', fontsize=16)

# Basic boxplot
axes[0, 0].boxplot(data[:, 0])
axes[0, 0].set_title('Basic Boxplot')

# Notched boxplot
axes[0, 1].boxplot(data[:, 1], notch=True)
axes[0, 1].set_title('Notched Boxplot')

# Changed outlier point symbols
axes[0, 2].boxplot(data[:, 2], flierprops=dict(marker='o', markerfacecolor='red', markersize=8))
axes[0, 2].set_title('Custom Outlier Symbols')

# Boxplot without outlier points
axes[1, 0].boxplot(data[:, 3], showfliers=False)
axes[1, 0].set_title('No Outlier Points')

# Horizontal boxplot
axes[1, 1].boxplot(data[:, 4], vert=False)
axes[1, 1].set_title('Horizontal Boxplot')

# Boxplot with changed whisker length (whis=1.5 is default, here we use 1.0)
axes[1, 2].boxplot(data[:, 5], whis=1.0)
axes[1, 2].set_title('Custom Whisker Length')

# Adjust layout
plt.tight_layout(rect=[0, 0, 1, 0.96])

# Show the plot
plt.show()