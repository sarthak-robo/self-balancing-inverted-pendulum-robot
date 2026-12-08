
import numpy as np

from parameters import M, m, l, I, b, g


def robot_dynamics(t, x, F):
    """
    State vector:
        x[0] = p       : base position (m)
        x[1] = p_dot   : base velocity (m/s)
        x[2] = theta   : body angle from upright (rad)
        x[3] = theta_dot: angular velocity (rad/s)

    Input:
        F : horizontal force (N)

    Returns:
        Time derivatives of the four states.
    """

    # Extract the state variables
    p = x[0]
    p_dot = x[1]
    theta = x[2]
    theta_dot = x[3]

    # Coefficient matrix for p_ddot and theta_ddot
    A_dyn = np.array([
        [M + m, m * l],
        [m * l, I + m * l**2]
    ])

    # Right-hand side of the equations of motion
    rhs = np.array([
        F - b * p_dot,
        m * g * l * np.sin(theta)
    ])

    # Solve for the accelerations
    p_ddot, theta_ddot = np.linalg.solve(A_dyn, rhs)


    # Return [p_dot, p_ddot, theta_dot, theta_ddot], state matrix, input matrix
    return np.array([p_dot,p_ddot,theta_dot,theta_ddot])
