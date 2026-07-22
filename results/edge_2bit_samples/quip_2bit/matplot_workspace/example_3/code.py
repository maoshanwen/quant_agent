import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.collections import PolyCollection
from matplotlib.path import Path
from matplotlib.ticker import FuncFormatter

# Set seed for reproducibility
np.random.seed(12345678)

# Generate data: 5 arrays of 150 sorted random numbers each
# Standard deviations from 2 to 6
data = [np.sort(np.random.normal(loc=0, scale=std, size=150)) for std in range(2, 7)]

# Calculate first quartile, median, third quartile, and whiskers
def calculate_stats(arr):
    q1 = np.percentile(arr, 25)
    med = np.percentile(arr, 50)
    q3 = np.percentile(arr, 75)
    whisker_low = np.min(arr)
    whisker_high = np.max(arr)
    return q1, med, q3, whisker_low, whisker_high

stats = [calculate_stats(arr) for arr in data]

# Create figure and subplots
fig, (ax1, ax2) = plt.subplots(1, 2, sharey=True, figsize=(12, 6))
fig.subplots_adjust(bottom=0.2, wspace=0.3)

# Function to create violin plot with custom stats
def custom_violin(ax, data, positions, stats, color='blue', edgecolor='black', alpha=0.5):
    # Create violin plot without internal features
    parts = ax.violinplot(data, positions=positions, showmeans=False, showmedians=False, showextrema=False)
    for pc in parts['bodies']:
        pc.set_facecolor(color)
        pc.set_edgecolor(edgecolor)
        pc.set_alpha(alpha)
    
    # Plot whiskers
    for i, (pos, (q1, med, q3, whisker_low, whisker_high)) in enumerate(zip(positions, stats)):
        ax.plot([pos, pos], [whisker_low, whisker_high], color='black', linewidth=1.5)
        ax.plot([pos, pos], [q1, q1], color='black', linewidth=1.5)
        ax.plot([pos, pos], [q3, q3], color='black', linewidth=1.5)
        ax.plot([pos, pos], [med, med], color='red', marker='o', markersize=6)

# First subplot: default violin plot
positions = [1, 2, 3, 4, 5]
parts = ax1.violinplot(data, positions=positions, showmeans=True, showmedians=True, showextrema=True)
ax1.set_title('Default Violin Plot')
ax1.set_xticks(positions)
ax1.set_xticklabels(['E', 'F', 'G', 'H', 'I'])

# Second subplot: customized violin plot
custom_violin(ax2, data, positions, stats, color='blue', edgecolor='black', alpha=0.5)
ax2.set_title('Customized Violin Plot')
ax2.set_xticks(positions)
ax2.set_xticklabels(['E', 'F', 'G', 'H', 'I'])

# Show the plot
plt.show()