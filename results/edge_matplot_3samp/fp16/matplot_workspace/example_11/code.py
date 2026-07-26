import numpy as np
import matplotlib.pyplot as plt

# Generate x values
x = np.linspace(-2, 2, 1000)

# Define the curves
gamma = 1.0
omega = 2.0

phase_field = 0.5 * (1 + np.tanh(gamma * x))
composition = 0.5 * (1 + np.tanh(omega * x))

# Create the plot
fig, ax = plt.subplots(figsize=(8, 6))

# Plot the curves
ax.plot(x, phase_field, color='blue', label='Phase Field')
ax.plot(x, composition, color='orange', label='Composition')

# Plot the sharp interface
ax.axvline(x=0, color='green', linestyle='--', label='Sharp Interface')
ax.axhline(y=0, color='green', linestyle='--', xmin=0, xmax=0.5)
ax.axhline(y=1, color='green', linestyle='--', xmin=0.5, xmax=1)

# Annotate the equations
ax.text(-1.8, 0.9, 'Phase Field: 1/2 * (1 + tanh(γ * x))', color='blue', fontsize=10)
ax.text(-1.8, 0.85, 'Composition: 1/2 * (1 + tanh(Ω * x))', color='orange', fontsize=10)
ax.text(-1.8, 0.8, 'γ = 1.0\nΩ = 2.0', fontsize=10)

# Add an arrow pointing to the intersection
intersection_x = 0
intersection_y = 0.5 * (1 + np.tanh(gamma * intersection_x))
ax.annotate('',
            xy=(intersection_x, intersection_y), xycoords='data',
            xytext=(intersection_x - 0.5, intersection_y + 0.1), textcoords='data',
            arrowprops=dict(arrowstyle="->", color='black'))

# Labels and legend
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.legend(loc='upper left')

# Set axis limits
ax.set_xlim(-2, 2)
ax.set_ylim(0, 1)

# Show the plot
plt.tight_layout()
plt.show()