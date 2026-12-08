
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from parameters import initial_angle, simulation_time
from model import robot_dynamics


# Initial state: [position, velocity, angle, angular velocity]
initial_state = np.array([
    0.0,
    0.0,
    initial_angle,
    0.0
])

# No controller: motor force is zero
F = 0.0

# Simulate the nonlinear model
solution = solve_ivp(
    fun=lambda t, x: robot_dynamics(t, x, F),
    t_span=(0, simulation_time),
    y0=initial_state,
    max_step=0.01,
    rtol=1e-7,
    atol=1e-9
)

if not solution.success:
    raise RuntimeError(solution.message)

# Extract the states
time = solution.t
position = solution.y[0]
velocity = solution.y[1]
angle = solution.y[2]
angular_velocity = solution.y[3]

# Convert angle from radians to degrees for plotting
angle_degrees = np.rad2deg(angle)

print("Open-loop simulation completed.")
print(f"Simulation duration: {time[-1]:.2f} seconds")
print(f"Initial angle: {angle_degrees[0]:.2f} degrees")
print(f"Final angle: {angle_degrees[-1]:.2f} degrees")
print(f"Final base position: {position[-1]:.4f} m")

# Plot body angle
plt.figure(figsize=(9, 5))
plt.plot(time, angle_degrees)
plt.axhline(0, linestyle="--")
plt.xlabel("Time (s)")
plt.ylabel("Body angle (degrees)")
plt.title("Open-Loop Body Angle")
plt.grid(True)
plt.tight_layout()


# Plot base position
plt.figure(figsize=(9, 5))
plt.plot(time, position)
plt.xlabel("Time (s)")
plt.ylabel("Base position (m)")
plt.title("Open-Loop Base Position")
plt.grid(True)
plt.tight_layout()
plt.show()
