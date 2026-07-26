import numpy as np
import matplotlib.pyplot as plt

# Generate the data
x = np.arange(0.0, 10.0, 0.02)
y = np.sin(3 * np.pi * x)

# Create the figure
fig = plt.figure(figsize=(4, 4))
ax = fig.add_subplot(111)

# Plot the line
ax.plot(x, y)

# Set axis limits
ax.set_xlim(-2, 10)
ax.set_ylim(-6, 6)

# Annotation for midpoint at x=5
ax.annotate('Midpoint', xy=(5, y[np.where(x == 5)[0]), xytext=(5.5, 0.5), arrowprops={'arrowhead_width': 0.3, 'color': 'red'})

# Annotation for peak
ax.annotate('Peak', xy=(x[np.argmax(y)], y[np.argmax(y]), xytext=(5.5, 0.5), arrowprops={'arrowhead_width': 0.3, 'color': 'blue')

# Annotation for data point (4, sin(12pi))
ax.annotate('data point (4, sin(12pi)', xy=(4, np.sin(12 * np.pi)), xytext=(4.5, 0.5), arrowprops={'arrowhead_width': 0.3, 'color': 'green')

# Text in top-left using axis coordinates
ax.text(0.1, 0.9, 'Sine Curve', fontsize=12)

# Text in bottom-right using figure coordinates
fig.text(0.8, 0.1, 'Created by PlotAgent', fontsize=12)

# Add arrows pointing to annotations
ax.annotate('', xy=(5, y[np.where(x == 5)[0]), xytext=(5.5, 0.5), arrowprops={'arrowhead_width': 0.3, 'color': 'red')

ax.annotate('', xy=(x[np.argmax(y)], y[np.argmax(y]), xytext=(5.5, 0.5), arrowprops={'arrowhead_width': 0.3, 'color': 'blue')

ax.annotate('', xy=(4, np.sin(12 * np.pi)), xytext=(4.5, 0.5), arrowprops={'arrowhead_width': 0.3, 'color': 'green')

# Show the plot
plt.show()