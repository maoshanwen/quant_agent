import matplotlib.pyplot as plt
import numpy as np

# Generate sample data
z = np.linspace(-1, 1, 100)
w = np.linspace(-1, 1, 100)

# Create a 3x3 grid of subplots with shared x-axis per column and y-axis per row
fig, axes = plt.subplots(3, 3, figsize=(12, 12), sharex='col', sharey='row', gridspec_kw={'wspace': 0, 'hspace': 0})
fig.suptitle('Sharing x per column, y per row', fontsize=16)

# Define the plots
plots = [
    (z, w),
    (z**3, w),
    (-z, w + 1),
    (-z**3, w + 2),
    (z**2, w**2),
    (-z**2, w**2 + 1),
    (z**2, -w**2 + 2),
    (-z**2, -w**2 + 3),
    (z, -w)
]

# Colors for each subplot
colors = ['black', 'blue', 'yellow', 'purple', 'brown', 'pink', 'grey', 'black', 'white']

# Labels for outermost subplots
x_labels = ['w', 'w', 'w']
y_labels = ['z', 'z', 'z']

# Plot each subplot
for i in range(3):
    for j in range(3):
        ax = axes[i, j]
        x, y = plots[i * 3 + j]
        ax.plot(x, y, color=colors[i * 3 + j])
        ax.set_xticks([])
        ax.set_yticks([])
        # Label only the outermost subplots
        if i == 2:
            ax.set_xlabel(x_labels[j], fontsize=12)
        if j == 0:
            ax.set_ylabel(y_labels[i], fontsize=12)

# Remove ticks from inner subplots
for i in range(3):
    for j in range(3):
        ax = axes[i, j]
        if i < 2:
            ax.set_xticks([])
        if j < 2:
            ax.set_yticks([])

plt.show()