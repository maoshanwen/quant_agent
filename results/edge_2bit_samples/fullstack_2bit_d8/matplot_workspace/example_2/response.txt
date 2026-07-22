```python
import numpy as np
import matplotlib.pyplot as plt

# Create a 3x3 grid of subplots
fig, axs = plt.subplots(3, 3, figsize=(12, 12), sharex='col', sharey='row', squeeze=False)
fig.suptitle('Sharing x per column, y per row')

# Define the data
w = np.linspace(-1, 1, 100)
w = np.reshape(w, (3, 3, 100))
z = np.linspace(-1, 1, 100)
z = np.reshape(z, (3, 3, 100))

# Plotting the first subplot
axs[0, 0].plot(w, z, 'b')
axs[0, 0].set_xlabel('w')
axs[0, 0].set_ylabel('z')

# Plotting the second subplot
axs[0, 1].plot(w, z**3, 'b')
axs[0, 1].set_xlabel('w')
axs[0, 1].set_ylabel('z')

# Plotting the third subplot
axs[0, 2].plot(w + 1, -z, 'b')
axs[0, 2].set_xlabel('w')
axs[0, 2].set_ylabel('z')

# Plotting the fourth subplot
axs[1, 0].plot(w + 2, -z**3, 'b')
axs[1, 0].set_xlabel('w')
axs[1, 0].set_ylabel('z')

# Plotting the fifth subplot
axs[1, 1].plot(w**2, z**2, 'b')
axs[1, 1].set_xlabel('w')
axs[1, 1].set_ylabel('z')

# Plotting the sixth subplot
axs[1, 2].plot(w**2 + 1, -z**2, 'b')
axs[1, 2].set_xlabel('w')
axs[1, 2].set_ylabel('z')

# Plotting the seventh subplot
axs[2, 0].plot(w**2 + 2, -z**2, 'b')
axs[2, 0].set_xlabel('w')
axs[2, 0].set_ylabel('z')

# Plotting the eighth subplot
axs[2, 1].plot(w**2 + 3, -z**2, 'b')
axs[2, 1].set_xlabel('w')
axs[2, 1].set_ylabel('z')

# Plotting the ninth subplot
axs[2, 2].plot(w, -z, 'b')
axs[2, 2].set_xlabel('w')
axs[2, 2].set_ylabel('z')

# Remove all labels from inner subplots
for ax in axs:
    for ax2 in axs:
        for ax3 in axs:
            for ax4 in axs:
                for ax5 in axs:
                    for ax6 in axs:
                        for ax7 in axs:
                            for ax8 in axs:
                                for ax9 in axs:
                                    for ax10 in axs:
                                        for ax11 in axs:
                                            for ax12 in axs:
                                                for ax13 in axs:
                                                    for ax14 in axs:
                                                        for ax15 in axs:
                                                            for ax16 in axs:
                                                                for ax17 in axs:
                                                                    for ax18 in axs:
                                                                        for ax19 in axs:
                                                                            for ax20 in axs:
                                                                                for ax21 in axs:
                                                                                    for ax22 in axs:
                                                                                        for ax23 in axs:
                                                                                            for ax24 in axs:
                                                                                                for ax25 in axs:
                                                                                                    for ax26 in axs:
                                                                                                        for ax27 in axs:
                                                                                                            for ax28 in axs:
                                                                                                                for ax29 in axs:
                                                                                                                    for ax30 in axs:
                                                                                                                        for ax31 in axs:
                                                                                                                            for ax32 in axs:
                                                                                                                                for ax33 in axs:
                                                                                                                                    for ax34 in axs:
                                                                                                                                        for ax35 in axs:
                                                                                                                                            for ax36 in axs:
                                                                                                                                                                                                                                                        for ax37 in axs: