import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Set random seed for reproducibility
np.random.seed(42)

# Generate x values from 0 to 29
x = np.arange(30)

# Generate y values as 30 random numbers
y_values = np.random.rand(30)

# Define colors for each layer
colors = ['purple', 'orange', 'grey', 'pink']

# Create a 3D plot
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

# Define the layers (k values)
k_values = [0, 1, 2, 3]

# Plot bars for each layer
for k, color in zip(k_values, colors):
    # Create z values for the current layer
    z = np.full_like(x, k)
    
    # Create a copy of the color array
    bar_colors = [color] * len(x)
    
    # Set the last bar to black
    bar_colors[-1] = 'black'
    
    # Plot the bars with 80% opacity
    ax.bar3d(x, z, np.zeros_like(x), 0.4, y_values, np.ones_like(x), 
             color=bar_colors, alpha=0.8, shade=True)

# Set labels
ax.set_xlabel('X Axis')
ax.set_ylabel('Layer (k)')
ax.set_zlabel('Y Axis')

# Set y-axis ticks to only show the discrete values of k
ax.set_yticks(k_values)
ax.set_yticklabels([f'k={k}' for k in k_values])

# Show the plot
plt.show()