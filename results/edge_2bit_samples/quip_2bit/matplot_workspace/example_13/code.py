import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, Polygon

# Sample data for bar plots
categories = ['A', 'B', 'C', 'D']
values = [10, 20, 15, 25]

# Create a figure and a mosaic of subplots
fig, axs = plt.subplot_mosaic([
    ['bar1', 'bar2'],
    ['bar3', 'bar4'],
    ['area_plot', 'area_plot']
], figsize=(10, 8))

# First row: two bar plots with different hatch patterns
axs['bar1'].bar(categories, values, hatch='//', color='lightblue', edgecolor='black')
axs['bar1'].set_title('Bar Plot 1')

axs['bar2'].bar(categories, values, hatch='xx', color='lightgreen', edgecolor='black')
axs['bar2'].set_title('Bar Plot 2')

# Second row: two bar plots with different hatch patterns
axs['bar3'].bar(categories, values, hatch='++', color='lightcoral', edgecolor='black')
axs['bar3'].set_title('Bar Plot 3')

axs['bar4'].bar(categories, values, hatch='\\', color='lightseagreen', edgecolor='black')
axs['bar4'].set_title('Bar Plot 4')

# Third row: filled area between x-axis and cosine curve
x = np.linspace(0, 2 * np.pi, 100)
y = np.cos(x)

axs['area_plot'].fill_between(x, y, color='magenta', hatch='*', alpha=0.5)
axs['area_plot'].set_title('Filled Area with Cosine Curve')

# Add an Ellipse and a Polygon to the center of the area plot
ellipse = Ellipse(xy=(np.pi, 0), width=0.5, height=0.3, edgecolor='black', facecolor='none', hatch='o')
polygon = Polygon([[np.pi - 0.2, -0.2], [np.pi + 0.2, -0.2], [np.pi, -0.4]], 
                  edgecolor='black', facecolor='none', hatch='*')

axs['area_plot'].add_patch(ellipse)
axs['area_plot'].add_patch(polygon)

# Adjust aspect ratio, x and y limits
axs['area_plot'].set_aspect('equal')
axs['area_plot'].set_xlim(0, 2 * np.pi)
axs['area_plot'].set_ylim(-1.5, 1.5)

# Display the plot
plt.tight_layout()
plt.show()