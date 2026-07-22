import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load the data
df = pd.read_csv('data.csv')

# Extract the relevant column
data = df['Women\'s millions of dollars']

# Calculate key statistics
median = data.median()
q1 = data.quantile(0.25)
q3 = data.quantile(0.75)
min_val = data.min()
max_val = data.max()

# Create a figure with two subplots
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), gridspec_kw={'height_ratios': [1, 2], 'hspace': 0.05})

# Remove axes for the box plot
ax1.axis('off')

# Create a box plot without borders
box = ax1.boxplot(data, vert=False, patch_artist=True, showfliers=False, widths=0.6)
for patch in box['boxes']:
    patch.set_facecolor('lightblue')

# Add quartile lines across both plots
for ax in [ax1, ax2]:
    ax.axvline(q1, color='red', linestyle='--', linewidth=1.5)
    ax.axvline(q3, color='red', linestyle='--', linewidth=1.5)

# Annotate key statistics on the box plot
ax1.text(0.05, 0.5, f'Median: {median:.2f}', transform=ax1.transAxes, fontsize=12, verticalalignment='center')
ax1.text(0.05, 0.4, f'Q1: {q1:.2f}', transform=ax1.transAxes, fontsize=12, verticalalignment='center')
ax1.text(0.05, 0.3, f'Q3: {q3:.2f}', transform=ax1.transAxes, fontsize=12, verticalalignment='center')
ax1.text(0.05, 0.2, f'Min: {min_val:.2f}', transform=ax1.transAxes, fontsize=12, verticalalignment='center')
ax1.text(0.05, 0.1, f'Max: {max_val:.2f}', transform=ax1.transAxes, fontsize=12, verticalalignment='center')

# Create histogram
ax2.hist(data, bins=20, edgecolor='black', alpha=0.7)
ax2.set_xlabel('Value')
ax2.set_ylabel('Frequency')
ax2.set_title('Frequency Distribution of Women\'s Millions of Dollars')

# Ensure the red dashed lines span both plots
for ax in [ax1, ax2]:
    ax.axvline(q1, color='red', linestyle='--', linewidth=1.5)
    ax.axvline(q3, color='red', linestyle='--', linewidth=1.5)

# Remove x-axis label from the top plot
ax1.set_xticks([])

# Show the plot
plt.tight_layout()
plt.show()