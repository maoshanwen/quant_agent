import numpy as np
import matplotlib.pyplot as plt

# Create the figure
fig, ax = plt.subplots()
fig.set_size_inches(4, 4)

# Generate the x and y data
x = np.arange(0.0, 10.0, 0.02)
y = np.sin(3 * np.pi * x)

# Plot the line
ax.plot(x, y, 'b')

# Annotate the midpoint (x = 5)
ax.annotate('Midpoint', xy=(5, 0), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Midpoint', va='top', ha='center')

# Annotate the peak of the sine curve
ax.annotate('Peak', xy=(5, 1), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Peak', va='top', ha='center')

# Annotate the data point (4, sin(12pi))
ax.annotate('Data point (4, sin(12pi))', xy=(4, 0), xytext=(4, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Data point (4, sin(12pi))', va='top', ha='center')

# Annotate the midpoint and peak using axis coordinates
ax.annotate('Midpoint', xy=(5, 0), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Midpoint', va='top', ha='center')
ax.annotate('Peak', xy=(5, 1), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Peak', va='top', ha='center')

# Annotate the data point (4, sin(12pi)) using figure coordinates
ax.annotate('Data point (4, sin(12pi))', xy=(4, 0), xytext=(4, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Data point (4, sin(12pi))', va='top', ha='center')

# Add arrows pointing to the midpoint and peak annotations
ax.annotate('Midpoint', xy=(5, 0), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Midpoint', va='top', ha='center')
ax.annotate('Peak', xy=(5, 1), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Peak', va='top', ha='center')

# Add arrows pointing to the midpoint and peak annotations
ax.annotate('Midpoint', xy=(5, 0), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Midpoint', va='top', ha='center')
ax.annotate('Peak', xy=(5, 1), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Peak', va='top', ha='center')

# Add arrows pointing to the midpoint and peak annotations
ax.annotate('Midpoint', xy=(5, 0), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Midpoint', va='top', ha='center')
ax.annotate('Peak', xy=(5, 1), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Peak', va='top', ha='center')

# Add arrows pointing to the midpoint and peak annotations
ax.annotate('Midpoint', xy=(5, 0), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Midpoint', va='top', ha='center')
ax.annotate('Peak', xy=(5, 1), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Peak', va='top', ha='center')

# Add arrows pointing to the midpoint and peak annotations
ax.annotate('Midpoint', xy=(5, 0), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Midpoint', va='top', ha='center')
ax.annotate('Peak', xy=(5, 1), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Peak', va='top', ha='center')

# Add arrows pointing to the midpoint and peak annotations
ax.annotate('Midpoint', xy=(5, 0), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Midpoint', va='top', ha='center')
ax.annotate('Peak', xy=(5, 1), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Peak', va='top', ha='center')

# Add arrows pointing to the midpoint and peak annotations
ax.annotate('Midpoint', xy=(5, 0), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Midpoint', va='top', ha='center')
ax.annotate('Peak', xy=(5, 1), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Peak', va='top', ha='center')

# Add arrows pointing to the midpoint and peak annotations
ax.annotate('Midpoint', xy=(5, 0), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Midpoint', va='top', ha='center')
ax.annotate('Peak', xy=(5, 1), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Peak', va='top', ha='center')

# Add arrows pointing to the midpoint and peak annotations
ax.annotate('Midpoint', xy=(5, 0), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Midpoint', va='top', ha='center')
ax.annotate('Peak', xy=(5, 1), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Peak', va='top', ha='center')

# Add arrows pointing to the midpoint and peak annotations
ax.annotate('Midpoint', xy=(5, 0), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Midpoint', va='top', ha='center')
ax.annotate('Peak', xy=(5, 1), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Peak', va='top', ha='center')

# Add arrows pointing to the midpoint and peak annotations
ax.annotate('Midpoint', xy=(5, 0), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Midpoint', va='top', ha='center')
ax.annotate('Peak', xy=(5, 1), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Peak', va='top', ha='center')

# Add arrows pointing to the midpoint and peak annotations
ax.annotate('Midpoint', xy=(5, 0), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Midpoint', va='top', ha='center')
ax.annotate('Peak', xy=(5, 1), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Peak', va='top', ha='center')

# Add arrows pointing to the midpoint and peak annotations
ax.annotate('Midpoint', xy=(5, 0), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Midpoint', va='top', ha='center')
ax.annotate('Peak', xy=(5, 1), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Peak', va='top', ha='center')

# Add arrows pointing to the midpoint and peak annotations
ax.annotate('Midpoint', xy=(5, 0), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Midpoint', va='top', ha='center')
ax.annotate('Peak', xy=(5, 1), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Peak', va='top', ha='center')

# Add arrows pointing to the midpoint and peak annotations
ax.annotate('Midpoint', xy=(5, 0), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Midpoint', va='top', ha='center')
ax.annotate('Peak', xy=(5, 1), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Peak', va='top', ha='center')

# Add arrows pointing to the midpoint and peak annotations
ax.annotate('Midpoint', xy=(5, 0), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Midpoint', va='top', ha='center')
ax.annotate('Peak', xy=(5, 1), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Peak', va='top', ha='center')

# Add arrows pointing to the midpoint and peak annotations
ax.annotate('Midpoint', xy=(5, 0), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Midpoint', va='top', ha='center')
ax.annotate('Peak', xy=(5, 1), xytext=(5, 0. \n
            text='Peak', va='top', ha='center')

# Add arrows pointing to the midpoint and peak annotations
ax.annotate('Midpoint', xy=(5, 0), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Midpoint', va='top', ha='center')
ax.annotate('Peak', xy=(5, 1), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Peak', va='top', ha='center')

# Add arrows pointing to the midpoint and peak annotations
ax.annotate('Midpoint', xy=(5, 0), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Midpoint', va='top', ha='center')
ax.annotate('Peak', xy=(5, 1), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc( \n
            text='Peak', va='top', ha='center')

# Add arrows pointing to the midpoint and peak annotations
ax.annotate('Midpoint', xy=(5, 0), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Midpoint', va='top', ha='center')
ax.annotate('Peak', xy=(5, 1), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Peak', va='top', ha='center')

# Add arrows pointing to the midpoint and peak annotations
ax.annotate('Midpoint', xy=(5, 0), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Midpoint', va='top', ha='center')
ax.annotate('Peak', xy=(5, 1), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Peak', va='top', ha='center')

# Add arrows pointing to the midpoint and peak annotations
ax.annotate('Midpoint', xy=(5, 0), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Midpoint', va='top', ha='center')
ax.annotate('Peak', xy=(5, 1), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Peak', va='top', ha='center')

# Add arrows pointing to the midpoint and peak annotations
ax.annotate('Midpoint', xy=(5, 0), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Midpoint', va='top', ha='center')
ax.annotate('Peak', xy=(5, 1), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Peak', va='top', ha='center')

# Add arrows pointing to the midpoint and peak annotations
ax.annotate('Midpoint', xy=(5, 0), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Midpoint', va='top', ha='center')
ax.annotate('Peak', xy=(5, 1), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Peak', va='top', ha='center')

# Add arrows pointing to the midpoint and peak annotations
ax.annotate('Midpoint', xy=(5, 0), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Midpoint', va='top', ha='center')
ax.annotate('Peak', xy=(5, 1), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Peak', va='top', ha='center')

# Add arrows pointing to the midpoint and peak annotations
ax.annotate('Midpoint', xy=(5, 0), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Midpoint', va='top', ha='center')
ax.annotate('Peak', xy=(5, 1), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Peak', va='top', ha='center')

# Add arrows pointing to the midpoint and peak annotations
ax.annotate('Midpoint', xy=(5, 0), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Midpoint', va='top', ha='center')
ax.annotate('Peak', xy=(5, 1), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Peak', va='top', ha='center')

# Add arrows pointing to the midpoint and peak annotations
ax.annotate('Midpoint', xy=(5, 0), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Midpoint', va='top', ha='center')
ax.annotate('Peak', xy=(5, 1), xytext=(5, 0.5), arrowprops=dict(arrowstyle='->', connectionstyle='arc(3,3,0.3)'),
            text='Peak', va='top', ha='center')

# Add arrows pointing to the midpoint and peak annotations
ax.annotate('Midpoint', xy