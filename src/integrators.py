import numpy as np

def rk4_step(f, state, u, params, dt):
    k1 = f(state, u, params)
    k2 = f(state + 0.5*dt*k1, u, params)
    k3 = f(state + 0.5*dt*k2, u, params)
    k4 = f(state + dt*k3, u, params)
    return state + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)

def symplectic_verlet_step(f, state, u, params, dt):
    """
    A simple Verlet-like integrator for splitting positions q and velocities v.
    State layout: [q0,q1,q2, v0,v1,v2]
    This is approximate for our non-separable system but good for energy-demo.
    """
    q = state[0:3].copy()
    v = state[3:6].copy()
    acc = f(state, u, params)[3:6]
    v_half = v + 0.5*dt*acc
    q_new = q + dt * v_half
    state_tmp = np.concatenate([q_new, v_half])
    acc_new = f(state_tmp, u, params)[3:6]
    v_new = v_half + 0.5*dt*acc_new
    return np.concatenate([q_new, v_new])
