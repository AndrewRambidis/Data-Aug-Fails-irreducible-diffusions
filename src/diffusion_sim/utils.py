import matplotlib.pyplot as plt
import numpy as np
from .core import EM_step, MBB


def simulate_gbm_path(X0, T, M, mu, sigma):
    h = T/M
    t_grid = np.linspace(0, T, M + 1)
    path = np.zeros(M + 1)
    path[0] = X0

    # iterations
    for i in range(M):
        X = path[i]
        path[i+1] = EM_step(X, T, M, mu, sigma)

    return t_grid, path

def simulate_bridge_path(X0, XT, T, M, sigma):
    h = T/M
    t_grid = np.linspace(0, T, M+1)
    path = np.zeros(M+1)
    path[0] = X0

    for m in range(M):
        X = path[m]
        path[m+1] = MBB(X, XT, m, M, h, sigma)
            
    return t_grid, path

def plot_path_gbm(t_grid, path):
    plt.figure(figsize=(10,5))
    plt.plot(t_grid, path, label="simulated path")
    plt.title("1D Geometric Brownian Motion")
    plt.xlabel("Time (t)")
    plt.ylabel("State (X_t)")
    plt.legend()
    plt.grid(True)

    plt.savefig("gbm_simulation.png", dpi=300, bbox_inches='tight')

    plt.close()


def plot_path_bridge(t_grid, path):
    plt.figure(figsize=(10,5))
    plt.plot(t_grid, path, label="simulated path")
    plt.title("Modified Brownian Bridge")
    plt.xlabel("Time (t)")
    plt.ylabel("State (U_t)")
    plt.legend()
    plt.grid(True)

    plt.savefig("mbb_simulation.png", dpi=300, bbox_inches='tight')

    plt.close()
