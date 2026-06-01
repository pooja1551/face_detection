import json
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Load landmarks
with open("landmarks.json", "r") as f:
    landmarks = json.load(f)

# Extract coordinates
x_vals = [point["x"] for point in landmarks]
y_vals = [point["y"] for point in landmarks]
z_vals = [point["z"] for point in landmarks]

# Create 3D plot
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

ax.scatter(x_vals, y_vals, z_vals, s=5)

ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")