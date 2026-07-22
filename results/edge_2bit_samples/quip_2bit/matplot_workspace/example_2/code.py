import matplotlib.pyplot as plt
import numpy as np

# Generate sample data
w = np.linspace(-2, 2, 100)
z = np.linspace(-2, 2, 100)

# Create a 3x3 grid of subplots with shared x-axis per column and y-axis per row
fig, axes = plt.subplots(3, 3, figsize=(12, 12), sharex='col', sharey='row', gridspec_kw={'wspace': 0, 'hspace': 0})

# Remove spacing between subplots
plt.subplots_adjust(wspace=0, hspace=0)

# Set the overall title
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

# Define colors
colors = ['black', 'blue', 'yellow', 'purple', 'brown', 'pink', 'grey', 'black', 'white']

# Plot each subplot
for i in range(3):
    for j in range(3):
        ax = axes[i, j]
        x, y = plots[i * 3 + j]
        ax.plot(x, y, color=colors[i * 3 + j])
        # Remove labels for inner subplots
        if i != 2 and j != 2:
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            ax.set_xticks(np.arange(-2, 3, 1))
            ax.set_yticks(np.arange(-2, 3, 1))

# Set labels only for the outermost subplots
for ax in axes.flat:
    if ax.is_last_row():
        ax.set_xlabel('w')
    if ax.is_first_col():
        ax.set_ylabel('z')

plt.show()