# 1. parameters setup
# Self-Balancing Robot Project
# Initial model parameters (SI units)

# Equivalent base and robot body masses
M = 0.5       # Base/wheel equivalent mass (kg)
m = 0.2       # Robot body mass (kg)

# Geometry and inertia
l = 0.3       # Pivot to body center of mass (m)
I = 0.006     # Body moment of inertia about its center of mass (kg m^2)

# Damping and gravity
b = 0.1       # Base damping coefficient (N s/m)
g = 9.81      # Gravitational acceleration (m/s^2)

# Initial conditions
initial_position = 0.0             # m
initial_velocity = 0.0             # m/s
initial_angle_deg = 5.0            # degrees
initial_angular_velocity = 0.0     # rad/s

# Convert initial angle to radians
import numpy as np
initial_angle = np.deg2rad(initial_angle_deg) #radian

# Simulation settings
simulation_time = 5.0   # seconds

if __name__ == "__main__":
    print("Robot parameters loaded successfully.")
    print(f"Initial tilt: {initial_angle:.4f} rad")
    print(f"Simulation duration: {simulation_time} s")
