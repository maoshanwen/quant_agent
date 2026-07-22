import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Set the random seed for reproducibility
np.random.seed(42)

# Create a 3D subplot
fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot(111, projection='3d')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_zlabel('z')

# Define the x values (0 to 29)
x = np.arange(0, 30)

# Define the y values as random numbers
y = np.random.randint(0, 10, size=30)

# Define the z values as random numbers
z = np.random.randint(0, 10, size=30)

# Define the colors for each layer
colors = ['purple', 'orange', 'grey', 'pink']

# Plot the bars
for i in range(4):
    # Use the colors for each layer
    ax.bar3D(x, y, z, x_dir=0, y_dir=1, z_dir=1, color=colors[i], alpha=0.8, label=f"Layer {i+1}")
    # Change the last bar of each set to black
    ax.bar3D(x[-1], y[-1], z[-1], x_dir=0, y_dir=1, z_dir=1, color='black', alpha=0.8, label=f"Layer {i+1}")

# Set the y-axis labels to the discrete values
ax.set_yticks(np.arange(0, 10, 1))
ax.set_ylabels(np.arange(0, 10, 1))

# Set the x-axis labels
ax.set_xticks(np.arange(0, 30, 1))
ax.set_xticks(np.arange(0, 30, 1))
ax.set_xticks(np.arange(0, 30, 1))

# Set the z-axis labels
ax.set_zticks(np.arange(0, 10, 1))
ax.set_zlabels(np.arange(0, 10, 1))

# Add a legend
ax.legend(loc='best')

# Show the plot
plt.show()