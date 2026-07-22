import numpy as np
import matplotlib.pyplot as plt

# Set the random seed for reproducibility
np.random.seed(42)

# Generate random values for angles and radii
angles = np.random.rand(200) * 2 * np.pi  # Angles between 0 and 2π
radii = np.random.rand(200) * 2  # Radii between 0 and 2

# Convert to Cartesian coordinates
x = radii * np.cos(angles)
y = radii * np.sin(angles)

# Calculate the area of each point proportional to the square of the radial distance
areas = (radii ** 2) * 100  # Scale factor for visibility

# Create a scatter plot with polar projection
fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot(111, projection='polar')

# Convert angles to radians (already done) and set color based on angle in HSV
# Hue is based on angle, Saturation and Value are fixed
hsv_colors = np.zeros((200, 3))
hsv_colors[:, 0] = angles / (2 * np.pi)  # Hue from 0 to 1
hsv_colors[:, 1] = 1.0  # Full saturation
hsv_colors[:, 2] = 1.0  # Full value

# Convert HSV to RGB
rgb_colors = plt.colors.hsv_to_rgb(hsv_colors)

# Plot the scatter
sc = ax.scatter(angles, radii, c=rgb_colors, s=areas, alpha=0.6, edgecolor='none')

# Add a color bar for reference (optional)
# cbar = plt.colorbar(sc, ax=ax, orientation='vertical')
# cbar.set_label('Angle (radians)')

# Set title
ax.set_title("Polar Scatter Plot with HSV Colors and Area Proportional to Radial Distance")

# Show the plot
plt.show()