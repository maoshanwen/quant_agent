import numpy as np
import matplotlib.pyplot as plt

# Set the random seed for reproducibility
np.random.seed(42)

# Generate random values for radial distance and angle
num_points = 200
r = np.random.rand(num_points) * 2  # Radial distance between 0 and 2
theta = np.random.rand(num_points) * 2 * np.pi  # Angle between 0 and 2π

# Convert to Cartesian coordinates
x = r * np.cos(theta)
y = r * np.sin(theta)

# Calculate the area of each point proportional to the square of the radial distance
area = np.pi * (r ** 2) * 10  # Scale factor 10 for visibility

# Calculate color in HSV space based on the angle
h = theta / (2 * np.pi)  # Hue from 0 to 1
s = np.ones_like(h) * 0.75  # Saturation
v = np.ones_like(h) * 0.75  # Value
colors = np.stack([h, s, v], axis=-1)

# Create a polar scatter plot
fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot(111, projection='polar')

# Plot the scatter
sc = ax.scatter(theta, r, c=colors, s=area, cmap='hsv', alpha=0.6)

# Add a color bar for reference (optional)
cbar = plt.colorbar(sc, ax=ax, shrink=0.6)
cbar.set_label('Hue (Angle)')

# Set title
ax.set_title("Polar Scatter Plot with HSV Colors and Area Proportional to Radial Distance")

# Show the plot
plt.show()