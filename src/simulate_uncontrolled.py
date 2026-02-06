import numpy as np
import matplotlib.pyplot as plt
import os

from src.dynamics import energy, quad_dynamics
from src.integrators import rk4_step, symplectic_verlet_step

params = {'m': 1.0, 'I': 0.01, 'l': 0.2}

def simulate():
    dt = 0.005
    T = 6.0
    steps = int(T / dt)

    # initial small tilt and vertical velocity
    state0 = np.array([0.0, 0.0, 0.2, 0.0, -0.1, 0.0])

    state_rk = state0.copy()
    state_sym = state0.copy()

    energies_rk = []
    energies_sym = []
    tlist = []

    for i in range(steps):
        t = i * dt
        tlist.append(t)
        energies_rk.append(energy(state_rk, params))
        energies_sym.append(energy(state_sym, params))
        u = np.array([0.0, 0.0])  # no perturbation
        state_rk = rk4_step(quad_dynamics, state_rk, u, params, dt)
        state_sym = symplectic_verlet_step(quad_dynamics, state_sym, u, params, dt)

    # make figures folder
    os.makedirs('figures', exist_ok=True)

    plt.figure(figsize=(8,4))
    plt.plot(tlist, energies_rk, label='RK4')
    plt.plot(tlist, energies_sym, label='Symplectic-ish')
    plt.xlabel('Time (s)')
    plt.ylabel('Mechanical Energy (J)')
    plt.legend()
    plt.title('Energy comparison: RK4 vs Symplectic-ish (passive)')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('figures/energy_comparison.png')
    print("Saved figures/energy_comparison.png")

if __name__ == "__main__":
    simulate()
