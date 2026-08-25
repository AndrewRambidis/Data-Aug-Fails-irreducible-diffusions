Small project confirming that: attempting to perform naive data augmentation 
techniques to perform Bayesian inference on irredicuble diffusions fails due
to the relationship between the quadratic variation of the diffusion and the
diffusion coefficient as the number of latent variables between two observations
gets large.

The results can be see in plots_graphs where I have plotted the updates of the 
diffusion coefficient for increasing values of M. As M increases, we see failure
to update the diffusion coeff.
