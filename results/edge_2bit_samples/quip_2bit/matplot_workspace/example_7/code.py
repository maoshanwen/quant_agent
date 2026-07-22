import numpy as np
import matplotlib.pyplot as plt

# Set the random seed for reproducibility
np.random.seed(42)

# Number of bars
num_bars = 30

# Generate positions (angles) for the bars
angles = np.linspace(0, 2 * np.pi, num_bars, endpoint=False)

# Generate diameters (heights) for the bars
diameters = np.linspace(0.5, 2.0, num_bars)

# Generate thicknesses (widths) for the bars
thicknesses = np.random.rand(num_bars)

# Normalize diameters for color mapping
norm_diameters = (diameters - diameters.min()) / (diameters.max() - diameters.min())

# Create a polar plot
fig, ax = plt.subplots(subplot_kw=dict(projection='polar'))

# Create the polar bar plot
bars = ax.bar(
    angles,
    diameters,
    width=thicknesses,
    bottom=0.0,
    color=plt.cm.viridis(norm_diameters),
    alpha=0.5
)

# Set the title
ax.set_title("Polar Bar Plot with Varying Thickness and Color", va='bottom')

# Show the plot
plt.show()