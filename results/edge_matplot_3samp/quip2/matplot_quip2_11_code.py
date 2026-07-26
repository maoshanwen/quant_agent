import numpy as np
import matplotlib.pyplot as plt

# Define the range of x values
x = np.linspace(-2, 2, 1000)

# Define the curves
gamma = 1.0
omega = 2.0

blue_curve = 0.5 * (1 + np.tanh(gamma * x))
orange_curve = 0.5 * (1 + np.tanh(omega * x))

# Create the plot
fig, ax = plt.subplots()

# Plot the curves
ax.plot(x, blue_curve, color='blue', label='Phase Field')
ax.plot(x, orange_curve, color='orange', label='Composition')

# Draw the sharp interface line
ax.plot([0, 0], [0, 1], color='green', linestyle='-', linewidth=2, label='Sharp Interface')

# Add text annotations
ax.text(-1.5, 0.8, 'Phase Field: 1/2 * (1 + tanh(gamma * x)', fontsize=10)
ax.text(-1.5, 0.6, 'Composition: 1/2 * (1 + tanh(omega * x)', fontsize=10)
ax.text(-1.5, 0.4, 'γ = 1.0', fontsize=10)
ax.text(-1.5, 0.2, 'Ω = 2.0', fontsize=10)

# Add arrow annotation pointing to the intersection of blue and orange curves
ax.annotate('Intersection', xy=(0.5, 0.5), xytext=(-1.5, 0.8), arrowprops={'arrowhead_width': 0.3, 'arrowhead_length': 0.3})

# Label axes
ax.set_xlabel('x')
ax.set_ylabel('y')

# Set axis limits
ax.set_xlim(-2, 2)
ax.set_ylim(0, 1)

# Add legend
ax.legend(loc='upper left')

# Display the plot
plt.show()