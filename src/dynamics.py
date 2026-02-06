import numpy as np

g = 9.81

def quad_dynamics(state, u, params):
    """
    Planar quadrotor dynamics.
    state = [x, z, theta, x_dot, z_dot, theta_dot]
    u = [u1, u2]
    """
    m = params.get('m', 1.0)
    I = params.get('I', 0.01)
    l = params.get('l', 0.2)

    x, z, th, x_dot, z_dot, th_dot = state
    u1, u2 = u
    U = u1 + u2

    x_dd = -(U / m) * np.sin(th)
    z_dd = (U / m) * np.cos(th) - g
    th_dd = (l * (u2 - u1)) / I

    return np.array([
        x_dot,
        z_dot,
        th_dot,
        x_dd,
        z_dd,
        th_dd
    ])

def energy(state, params):
    """
    Mechanical energy = kinetic + potential.

    state: [x, z, theta, x_dot, z_dot, theta_dot]
    params: dict with keys 'm' (mass) and 'I' (moment of inertia)
    Returns scalar energy in SI units (J).
    """
    m = params.get('m', 1.0)
    I = params.get('I', 0.01)

    x, z, th, x_dot, z_dot, th_dot = state

    KE = 0.5 * m * (x_dot**2 + z_dot**2) + 0.5 * I * (th_dot**2)
    PE = m * g * z

    return KE + PE
