import numpy as np
import matplotlib.pyplot as plt

# Set up the figure
fig, ax = plt.subplots()
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_xlim(-2, 2)
ax.set_ylim(0, 1)

# Define the equations
gamma = 1.0
omega = 2.0

# Compute the curves
x = np.linspace(-2, 2, 100)
y_phase_field = 0.5 * (1 + np.tanh(gamma * x))
y_composition = 0.5 * (1 + np.tanh(omega * x))

# Plot the curves
ax.plot(x, y_phase_field, 'b', label='Phase Field')
ax.plot(x, y_composition, 'orange', label='Composition')
ax.axvline(0, 'green', label='Sharp Interface')
ax.axhline(0, 'green')
ax.axhline(1, 'green')

# Add the text annotations
ax.text(-1, 0.8, 'Phase Field: 1/2 * (1 + tanh(gamma * x))', color='blue')
ax.text(-1, 0.6, 'Composition: 1/2 * (1 + tanh(omega * x))', color='orange')
ax.text(-1, 0.4, 'γ = 1.0\nΩ = 2.0', color='green')

# Add the arrow annotation
ax.annotate('',
          xy=(0, 0.5),
          xytext=(0, 0.8),
          arrowprops=dict(facecolor='green', shrink=0.01))
ax.annotate('',
          xy=(0, 0.5),
          xytext=(0, 0.8),
          arrowprops=dict(facecolor='green', shrink=0.01))

# Add the legend
ax.legend(loc='upper left', fontsize=12)

# Show the plot
plt.show()