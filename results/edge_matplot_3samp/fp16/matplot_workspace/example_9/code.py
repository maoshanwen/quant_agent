import numpy as np
import matplotlib.pyplot as plt

# Generate data
x = np.arange(0.0, 10.0, 0.02)
y = np.sin(3 * np.pi * x)

# Create figure and axis
fig, ax = plt.subplots(figsize=(4, 4))

# Plot the line
ax.plot(x, y, label='Sine Curve')

# Annotate midpoint at x=5
midpoint_x = 5
midpoint_y = np.sin(3 * np.pi * midpoint_x)
ax.annotate('Midpoint', xy=(midpoint_x, midpoint_y), xytext=(midpoint_x + 0.5, midpoint_y + 0.5),
            arrowprops=dict(facecolor='black', shrink=0.05), fontsize=9)

# Find peak of the sine curve
peak_index = np.argmax(y)
peak_x = x[peak_index]
peak_y = y[peak_index]
ax.annotate('Peak', xy=(peak_x, peak_y), xytext=(peak_x - 1, peak_y - 1),
            arrowprops=dict(facecolor='black', shrink=0.05), fontsize=9)

# Annotate specific data point (4, sin(12pi))
data_point_x = 4
data_point_y = np.sin(3 * np.pi * data_point_x)
ax.annotate('data point (4, sin(12π))', xy=(data_point_x, data_point_y), xytext=(data_point_x + 0.5, data_point_y + 0.5),
            arrowprops=dict(facecolor='black', shrink=0.05), fontsize=9)

# Add text in top-left using axis coordinates
ax.text(0.05, 0.95, 'Sine Curve', transform=ax.transAxes, fontsize=12, verticalalignment='top')

# Add text in bottom-right using figure coordinates
fig.text(0.95, 0.05, 'Created by PlotAgent', fontsize=10, ha='right', va='bottom')

# Set axis limits
ax.set_xlim(-2, 10)
ax.set_ylim(-6, 6)

# Show plot
plt.show()