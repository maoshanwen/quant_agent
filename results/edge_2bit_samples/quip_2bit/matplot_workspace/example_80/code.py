import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
from matplotlib.colors import Normalize

# Load elevation data from CSV
data = pd.read_csv("data.csv", header=None)
elevation = data.values

# Create meshgrid for x and y coordinates
x = np.arange(elevation.shape[1])
y = np.arange(elevation.shape[0])
x, y = np.meshgrid(x, y)

# Create figure and 3D axis
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

# Base layer: 2D terrain map (colored surface)
surf = ax.plot_surface(x, y, elevation, cmap=cm.terrain, shade=True, alpha=0.7)

# Second layer: 3D terrain in saddlebrown color
ax.plot_surface(x, y, elevation, color='saddlebrown', alpha=0.5, rstride=4, cstride=4)

# Third layer: Colored contour lines
contour = ax.contour(x, y, elevation, zdir='z', offset=np.min(elevation), cmap=cm.coolwarm, linewidths=2)

# Top layer: 3D grid overlay
ax.w_xaxis.set_major_locator(plt.MaxNLocator(5))
ax.w_yaxis.set_major_locator(plt.MaxNLocator(5))
ax.w_zaxis.set_major_locator(plt.MaxNLocator(5))

# Set labels
ax.set_xlabel('X Coordinate')
ax.set_ylabel('Y Coordinate')
ax.set_zlabel('Height (m)')

# Set z-axis limits to ensure all layers are visible
z_min = np.min(elevation)
z_max = np.max(elevation)
ax.set_zlim(z_min - 1, z_max + 1)

# Add color bar for elevation
norm = Normalize(vmin=np.min(elevation), vmax=np.max(elevation))
sm = cm.ScalarMappable(cmap=cm.terrain, norm=norm)
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax, orientation='vertical', shrink=0.5)
cbar.set_label('Height (m)')

# Adjust view angle
ax.view_init(elev=20, azim=-35)

# Show plot
plt.tight_layout()
plt.show()