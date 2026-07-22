import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

# Load the data from the CSV file
data = pd.read_csv("data.csv")

# Extract the relevant columns
acceleration = data["0-60 mph(sec)"]
mileage = data["Gas Mileage(mpg)"]
power = data["Power(kW)"]
engine_displacement = data["Engine Displacement(cc)"]

# Normalize engine displacement for color mapping
norm = Normalize(vmin=engine_displacement.min(), vmax=engine_displacement.max())
colors = plt.cm.viridis(norm(engine_displacement))  # Using viridis for a modern look

# Create the figure and 3D axis
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

# Plot 3D scatter points
sc = ax.scatter(
    acceleration,
    mileage,
    power,
    c=colors,
    s=engine_displacement * 0.5,  # Scale size for visibility
    alpha=0.7,
    edgecolor='none'
)

# Projections on XY, ZX, and YZ planes
ax.scatter(
    acceleration,
    mileage,
    np.zeros_like(power),
    c='blue',
    s=engine_displacement * 0.5,
    alpha=0.3,
    label='XY Projection'
)
ax.scatter(
    acceleration,
    np.zeros_like(mileage),
    power,
    c='red',
    s=engine_displacement * 0.5,
    alpha=0.3,
    label='ZX Projection'
)
ax.scatter(
    np.zeros_like(acceleration),
    mileage,
    power,
    c='green',
    s=engine_displacement * 0.5,
    alpha=0.3,
    label='YZ Projection'
)

# Add color bar
sm = ScalarMappable(cmap='viridis', norm=norm)
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax, orientation='vertical', shrink=0.6)
cbar.set_label('Engine Displacement (cc)')

# Set labels
ax.set_xlabel('Acceleration (0-60 mph, sec)', fontsize=10)
ax.set_ylabel('Gas Mileage (mpg)', fontsize=10)
ax.set_zlabel('Power (kW)', fontsize=10)

# Set title
ax.set_title('3D Scatter Plot of Car Attributes', fontsize=12)

# Adjust view for better perspective
ax.view_init(elev=20, azim=35)

# Remove the projection labels from the legend
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles[:-3], labels[:-3], loc='upper right')

# Show the plot
plt.tight_layout()
plt.show()