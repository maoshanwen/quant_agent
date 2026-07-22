import matplotlib.pyplot as plt
import numpy as np

# Data for the pie chart
fruits = ['Apples', 'Oranges', 'Bananas']
proportions = [35, 45, 20]

# Data for the stacked bar chart
age_groups = ['Under 18', '18-30', '30-50', 'Over 50']
apple_support = [25, 40, 20, 15]

# Create a figure with two subplots: one for pie chart and one for stacked bar chart
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

# Pie chart
wedges, texts = ax1.pie(proportions, labels=fruits, autopct='%1.1f%%', startangle=90)
ax1.set_title('Fruit Distribution in Basket')
ax1.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.

# Separate the 'Apples' slice
for wedge in wedges:
    if wedge.get_label() == 'Apples':
        wedge.set_edgecolor('black')
        wedge.set_linewidth(1.5)
        wedge.set_label('Apples (Separated)')

# Stacked bar chart
bar_width = 0.4
bar_positions = np.arange(len(age_groups))

ax2.bar(bar_positions, apple_support, label='Apples', color='lightblue', width=bar_width)
ax2.set_xticks(bar_positions)
ax2.set_xticklabels(age_groups)
ax2.set_ylabel('Percentage of Support')
ax2.set_title('Support for Apples by Age Group')
ax2.legend()

# Connect the separated pie slice to the stacked bar chart
# Get the center of the 'Apples' wedge
for wedge in wedges:
    if wedge.get_label() == 'Apples':
        center_angle = wedge.theta2
        radius = wedge.r
        x = radius * np.cos(np.deg2rad(center_angle))
        y = radius * np.sin(np.deg2rad(center_angle))
        ax1.plot([x, 0], [y, 0], color='black', linewidth=1)
        ax2.plot([0, bar_positions[0]], [0, apple_support[0]], color='black', linewidth=1)

# Adjust layout
plt.tight_layout()
plt.show()