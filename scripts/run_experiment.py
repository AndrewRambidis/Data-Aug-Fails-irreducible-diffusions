import matplotlib.pyplot as plt
import numpy as np

from diffusion_sim.utils import simulate_gbm_path, plot_path_gbm, plot_path_bridge, simulate_bridge_path
from diffusion_sim.core import update_sigma

# # Parameters
# X0 = 100.0
# T = 1.0
# XT = 120
# M = 100
# mu = 0.05
# sigma = 10

# t_grid_gbm, path_gbm = simulate_gbm_path(X0, T, 10000, mu, 0.2)
# t_grid_bridge, path_bridge = simulate_bridge_path(X0, XT, T, M, sigma)

# plot_path_gbm(t_grid_gbm, path_gbm)
# plot_path_bridge(t_grid_bridge, path_bridge)

# 2. Experiment Setup
X0 = 100.0             # Observation at t=0
XT = 120.0             # Observation at t=T
T = 1.0                # Total time
fixed_mu = 0.0         # Assume drift is 0 for this experiment
M = 5000                  # NUMBER OF IMPUTED STEPS (Tune this to see the trap!)

N_ITERATIONS = 2000
sigma_chain = np.zeros(N_ITERATIONS)
sigma_chain[0] = 0.5   # Initial terrible guess for volatility
accepted_count = 0

# 3. The Gibbs Sampler Loop
print(f"Running MCMC with M={M} imputed points...")
for k in range(1, N_ITERATIONS):
    current_sigma = sigma_chain[k-1]

    _, path = simulate_bridge_path(X0, XT, T, M, current_sigma)

    h = T/M
    new_sigma, accepted = update_sigma(path, h, fixed_mu, current_sigma)

    # Record the results
    sigma_chain[k] = new_sigma
    if accepted:
        accepted_count += 1

# 4. Results & Plotting
acceptance_rate = (accepted_count / (N_ITERATIONS - 1)) * 100
print(f"Acceptance Rate: {acceptance_rate:.2f}%")

plt.figure(figsize=(10, 4), dpi=150)
plt.plot(sigma_chain, label=f"M={M}", color="#1f77b4", linewidth=1.5)
plt.title(f"MCMC Trace for Volatility ($\sigma$) | Acceptance: {acceptance_rate:.1f}%")
plt.xlabel("Iteration")
plt.ylabel("$\sigma$ value")
plt.grid(True)
plt.legend()

plt.savefig("result.png", dpi=300, bbox_inches='tight')
