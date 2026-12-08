
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from parameters import M, m, l, I, b, g

# ==========================================
# 1. PD controller gains
# ==========================================

Kp = 12.5870
Kd = 1.9400

# Maximum allowed horizontal control force (N)
MAX_FORCE = 20.0

# Simulation settings
SIMULATION_TIME = 5.0
INITIAL_ANGLE_DEG = 5.0

# State vector:
# x = [position, velocity, angle, angular_velocity]

initial_state = [
    0.0,
    0.0,
    np.deg2rad(INITIAL_ANGLE_DEG),
    0.0
]


# ==========================================
# 2. PD controller
# ==========================================

def pd_controller(angle, angular_velocity):

    # PD control law
    force = (
        Kp * angle
        + Kd * angular_velocity
    )

    # Limit control force
    force = np.clip(force, -MAX_FORCE, MAX_FORCE)

    return force


# ==========================================
# 3. Nonlinear robot model with PD control
# ==========================================

def robot_dynamics(t, state):

    position, velocity, angle, angular_velocity = state

    # Calculate control force
    force = pd_controller(
        angle,
        angular_velocity
    )

    # Robot dynamics
    J = I + m * l**2
    D = (M + m) * J - (m * l)**2

    # Linear acceleration equation
    rhs1 = (
        force
        - b * velocity
        + m * l * angular_velocity**2 * np.sin(angle)
    )

    # Angular acceleration equation
    rhs2 = m * g * l * np.sin(angle)

    acceleration = (
        J * rhs1
        - m * l * np.cos(angle) * rhs2
    ) / D

    angular_acceleration = (
        (M + m) * rhs2
        - m * l * np.cos(angle) * rhs1
    ) / D

    return [
        velocity,
        acceleration,
        angular_velocity,
        angular_acceleration
    ]


# ==========================================
# 4. Run simulation
# ==========================================

time_points = np.linspace(
    0,
    SIMULATION_TIME,
    1000
)

solution = solve_ivp(
    robot_dynamics,
    [0, SIMULATION_TIME],
    initial_state,
    t_eval=time_points,
    rtol=1e-7,
    atol=1e-9
)

if not solution.success:
    raise RuntimeError(solution.message)

t = solution.t

position = solution.y[0]
velocity = solution.y[1]
angle = solution.y[2]
angular_velocity = solution.y[3]


# ==========================================
# 5. Calculate control force
# ==========================================

force = np.array([
    pd_controller(th, th_dot)
    for th, th_dot in zip(
        angle,
        angular_velocity
    )
])


# ==========================================
# 6. Display results
# ==========================================

print("PD Controller Results")
print("---------------------")

print(f"Kp = {Kp}")
print(f"Kd = {Kd}")

print(
    f"Initial angle: {INITIAL_ANGLE_DEG:.2f} degrees"
)

print(
    f"Final angle: {np.rad2deg(angle[-1]):.4f} degrees"
)

print(
    f"Final position: {position[-1]:.4f} m"
)

print(
    f"Maximum absolute force: {np.max(np.abs(force)):.4f} N"
)


# ==========================================
# 7. Plot results
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(t, np.rad2deg(angle))

plt.axhline(0, linestyle="--")

plt.xlabel("Time (s)")
plt.ylabel("Body angle (degrees)")
plt.title("PD Controller: Robot Body Angle")

plt.grid(True)
plt.tight_layout()


plt.figure(figsize=(10, 5))

plt.plot(t, position)

plt.xlabel("Time (s)")
plt.ylabel("Position (m)")
plt.title("PD Controller: Robot Position")

plt.grid(True)
plt.tight_layout()


plt.figure(figsize=(10, 5))

plt.plot(t, force)

plt.axhline(MAX_FORCE, linestyle="--")
plt.axhline(-MAX_FORCE, linestyle="--")

plt.xlabel("Time (s)")
plt.ylabel("Control force (N)")
plt.title("PD Controller: Applied Force")

plt.grid(True)
plt.tight_layout()

plt.show()
