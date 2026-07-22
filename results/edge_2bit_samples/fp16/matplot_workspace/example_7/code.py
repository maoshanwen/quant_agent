import numpy as np
import matplotlib.pyplot as plt

# Set the random seed for reproducibility
np.random.seed(42)

# Number of bars
num_bars = 30

# Generate positions (angles) for the bars
angles = np.linspace(0, 2 * np.pi, num_bars, endpoint=False)

# Generate diameters (linearly spaced from 0.1 to 1.0)
diameters = np.linspace(0.1, 1.0, num_bars)

# Generate thicknesses (random values between 0.05 and 0.2)
thicknesses = np.random.uniform(0.05, 0.2, num_bars)

# Normalize diameters to [0, 1] for color mapping
norm_diameters = (diameters - diameters.min()) / (diameters.max() - diameters.min())

# Create a polar plot
fig, ax = plt.subplots(subplot_kw=dict(projection='polar'))

# Create the bars
bars = ax.bar(
    angles,
    diameters,
    thicknesses,
    bottom=0.0,
    color=plt.cm.viridis(norm_diameters),
    alpha=0.5
)

# Set title
ax.set_title("Polar Bar Plot with Varying Diameters and Thicknesses")

# Show the plot
plt.show()