import numpy as np
import matplotlib.pyplot as plt

# Define the parameters
gamma = 1.0
omega = 2.0

# Create the plot
fig, ax = plt.subplots()
ax.set_xlim(-2, 2)
ax.set_ylim(0, 1)
ax.set_xlabel('x')
ax.set_ylabel('y')

# Draw the blue curve (Phase Field)
x = np.linspace(-2, 2, 100)
blue_curve = 0.5 * (1 + np.tanh(gamma * x))
ax.plot(x, blue_curve, color='blue', label='Phase Field')

# Draw the orange curve (Composition)
orange_curve = 0.5 * (1 + np.tanh(omega * x))
ax.plot(x, orange_curve, color='orange', label='Composition')

# Draw the green vertical line (Sharp Interface)
sharp_interface = np.zeros(100)
sharp_interface[50] = 1
sharp_interface[50] = 1
ax.plot([0, 0], [0, 1], color='green', label='Sharp Interface')

# Draw the green horizontal lines (Sharp Interface)
ax.plot([0, 0], [0, 1], color='green')
ax.plot([0, 0], [0, 1], color='green')

# Add text annotations
ax.text(-1.5, 0.8, 'Phase Field: 1/2 * (1 + tanh(gamma * x))', color='blue')
ax.text(-1.5, 0.6, 'Composition: 1/2 * (1 + tanh(omega * x))', color='orange')
ax.text(-1.5, 0.4, 'γ = 1.0\nΩ = 2.0', color='green')

# Add arrow annotation
ax.annotate('Arrow Annotation', xy=(0.5, 0.5), xytext=(0.7, 0.7), color='green', arrowprops=dict(facecolor='green'))

# Add legend
ax.legend(loc='upper left')

# Display the plot
plt.show()