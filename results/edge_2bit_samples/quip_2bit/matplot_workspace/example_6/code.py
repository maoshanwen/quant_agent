import numpy as np
import matplotlib.pyplot as plt

# Data
data = np.array([[80., 20.], [50., 50.], [40., 60.]])

# Normalize data to 2 pi
normalized_data = data / data.sum() * 2 * np.pi

# Create a colormap with 20 colors
cmap = plt.get_cmap('tab20')

# Define color arrays
outer_colors = cmap(np.arange(3) * 4)
inner_colors = cmap([1, 2, 5, 6, 9, 10])

# Create a polar plot
fig = plt.figure()
ax = fig.add_subplot(111, polar=True)
ax.set_theta_offset(np.pi / 2)
ax.set_theta_direction(-1)

# Outer pie plot
widths_outer = normalized_data.sum(axis=1)
angles_outer = np.linspace(0, 2 * np.pi, len(widths_outer), endpoint=False).repeat(2)
widths_outer = np.concatenate([widths_outer, widths_outer])
colors_outer = np.concatenate([outer_colors, outer_colors])

# Inner pie plot
widths_inner = normalized_data.flatten()
angles_inner = np.linspace(0, 2 * np.pi, len(widths_inner), endpoint=False).repeat(2)
widths_inner = np.concatenate([widths_inner, widths_inner])
colors_inner = np.concatenate([inner_colors, inner_colors])

# Plot bars
ax.bar(angles_outer, widths_outer, color=colors_outer, edgecolor='white', linewidth=1)
ax.bar(angles_inner, widths_inner, color=colors_inner, edgecolor='white', linewidth=1)

# Turn off axis
ax.set_xticks([])
ax.set_yticks([])

# Set title
plt.title('Pie plot with bar method and polar coordinates')

# Show plot
plt.show()