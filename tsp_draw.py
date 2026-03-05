'''
This is a script written by Randal S. Olson (randalolson.com) for the Traveling Salesman Portrait project.

More information on the project can be found on my blog:

http://www.randalolson.com/2018/04/11/traveling-salesman-portrait-in-python/

Please check my project repository for information on how this script can be used and shared:

https://github.com/rhiever/Data-Analysis-and-Machine-Learning-Projects
'''

import os
import math
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from tsp_solver.greedy_numpy import solve_tsp
from scipy.spatial.distance import pdist, squareform
from rdp import rdp  # Added for path simplification

# 1. Load the image and apply Floyd-Steinberg Dithering (Method 2)
original_image = Image.open("adi.png")
bw_image = original_image.convert('1', dither=Image.FLOYDSTEINBERG)

bw_image_array = np.array(bw_image, dtype=int)
black_indices = np.argwhere(bw_image_array == 0)

# We can safely reduce the sample size because dithering is more efficient
NUM_POINTS = 5000
chosen_black_indices = black_indices[np.random.choice(black_indices.shape[0], replace=False, size=NUM_POINTS)]

# 2. Calculate distances and solve TSP
distances = pdist(chosen_black_indices)
distance_matrix = squareform(distances)
optimized_path = solve_tsp(distance_matrix)

optimized_path_points = [chosen_black_indices[x] for x in optimized_path]

# 3. Simplify the path (Method 1)
# Epsilon of 1.0 is a good starting point. Increase it (e.g., 1.5, 2.0) for fewer segments.
simplified_path = rdp(optimized_path_points, epsilon=1.0)

# 4. Plot the result
plt.figure(figsize=(8, 10), dpi=100)

# Notice we are plotting 'simplified_path' instead of 'optimized_path_points'
plt.plot([x[1] for x in simplified_path], [x[0] for x in simplified_path], color='black', lw=1)

plt.xlim(0, 600)
plt.ylim(0, 800)
plt.gca().invert_yaxis()
plt.xticks([])
plt.yticks([])

# Print the reduction stats to your console
print(f"Original points sampled: {NUM_POINTS}")
print(f"Segments before RDP: {NUM_POINTS - 1}")
print(f"Segments after RDP: {len(simplified_path) - 1}")

plt.savefig('aditsp.png', bbox_inches='tight')