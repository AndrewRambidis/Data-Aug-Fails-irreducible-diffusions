import numpy as np


def drift_fn(X, mu):
    return (mu*X).astype(float)

def diffusion_fn(X, sigma):
    return (sigma * X).astype(float)

# Euler-Maruyama update
def EM_step(X, T, M, mu, sigma):
    drift = drift_fn(X, mu)
    diff = diffusion_fn(X, sigma)
    Z = np.random.normal(0,1)
    h = T / M
    return X + drift*h + diff*np.sqrt(h)*Z

# Modified Brownian Bridge 
def MBB(X, XT, m, M,  h, sigma):
    drift = (XT - X) / (M - m)
    diff = diffusion_fn(X, sigma)
    var = (h * (M - m - 1)) / (M - m)
    Z = np.random.normal(0,1)
    return X + drift + np.sqrt(var) * diff * Z

# log likelihood
def gbm_path_log_likelihood(path, h, mu, sigma):
    Xm = path[:-1]
    Xm1 = path[1:]
    drift = drift_fn(Xm, mu)
    diff = diffusion_fn(Xm, sigma)
    means = Xm + h*drift
    variances = (sigma**2) * (Xm**2) * h

    step_log_pdf = -0.5 * np.log(2 * np.pi * variances) - ((Xm1 - means)**2) / (2 * variances)

    return np.sum(step_log_pdf)


# Update sigma
def update_sigma(path, h, mu, sigma_current, proposal_width=1.0):
    # proposal
    sigma_star = sigma_current + np.random.normal(0,proposal_width)
    
    # Prior check
    if sigma_star <= 0:
        return sigma_current, False
    
    # Compute log likelihoods
    log_lik_current = gbm_path_log_likelihood(path, h, mu, sigma_current)
    log_lik_star = gbm_path_log_likelihood(path, h, mu, sigma_star)

    log_alpha = log_lik_star - log_lik_current

    # Aceept/Reject
    u = np.random.normal(0,1)
    if np.log(u) < log_alpha:
        return sigma_star, True
    else:
        return sigma_current, False


