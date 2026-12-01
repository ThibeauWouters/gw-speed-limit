# Rung 7: the calibration uncertainty

The seventh rung includes the uncertainty in the calibration of the detectors, as the LVK analyses do. This changes
the likelihood, so the posterior and the evidence are not expected to be those of the earlier rungs, and from this
rung on the evidence is compared with that of this rung.

## The model

Following bilby, the waveform in each detector is multiplied by

$$
K(f) = \left(1 + \delta A(f)\right) \frac{2 + i \delta\phi(f)}{2 - i \delta\phi(f)},
$$

where $\delta A$ and $\delta\phi$ are cubic splines in $\log f$ through a set of nodes, whose values have independent
Gaussian priors (`gwsl.calibration`). For GW150914, the dataset holds these priors as the LVK analysis used them: 10
nodes per detector from 20 to 896 Hz (`gwsl.calibration.calibration_prior`). For GW170817, it holds only the envelopes
released with GWTC-1, and the prior is built from them as bilby does (`gwsl.calibration.envelope_prior`), with 10
nodes over the analysis band and the envelopes read as corrections of the template, as in the LALInference analyses
of GWTC-1.

## The marginalisation

Sampling the values at the nodes would add 20 parameters per detector. Instead, the likelihood is marginalised over
them analytically in every call (`gwsl.calibration.marginal`), as follows:

1. the mean of the prior is applied exactly, by dividing the data by $K$ at the mean and the PSD by $|K|^2$ there;
2. the fluctuations about the mean enter $\langle d | h \rangle$ to first order and $\langle h | h \rangle$ to second
   order, and the log likelihood, marginalised over the phase, is expanded to second order in them and integrated
   against their Gaussian prior in closed form,

$$
\ln \mathcal{L}_\mathrm{marg} = \ln \mathcal{L}(0) + \tfrac{1}{2} g^T (F + \Sigma^{-1})^{-1} g
- \tfrac{1}{2} \ln \det (1 + \Sigma F),
$$

with $g$ and $F$ the gradient and minus the Hessian of $\ln \mathcal{L}$ with respect to the fluctuations, and
$\Sigma$ their prior covariance. The matrix $F + \Sigma^{-1}$ is block diagonal, with one block for the amplitude and
one for the phase of each detector, up to a correction of rank two from the marginalisation over the phase, so the
solve and the determinant reduce to Cholesky factorisations of the $10 \times 10$ blocks and a $2 \times 2$ system.
Where the expansion is not valid, which happens only for waveforms that fit the data poorly, the likelihood at the
mean of the prior is used. On a simulated two-detector signal, the marginal agrees with a Monte Carlo integral over
the prior, with the exact $K(f)$, to 0.02.

In the binned likelihood, the contribution of each bin to $\langle d | h \rangle$ and $\langle h | h \rangle$ is kept
rather than summed, and the splines are evaluated at the centres of the bins. The exact likelihood of the refits is
marginalised in the same way on every frequency (`gwsl.likelihood.calibrated_likelihood`).

```bash
gwsl run GW150914 --rung 7 --seeds 1 2 3 --out results
gwsl run GW170817 --rung 7 --seeds 1 2 3 --out results
```

## Results

We ran three seeds of each on an NVIDIA RTX 4500 Ada. The marginalisation over the calibration costs about a factor
of five in a stage of GW150914 and of four in one of GW170817, which brings the analyses to 6 s and 12 s:

| | $\ln Z$, rung 6 | $\ln Z$, rung 7 | Total, rung 6 [s] | Total, rung 7 [s] |
|---|---|---|---|---|
| GW150914, IMRPhenomD | 261.51, 261.73, 261.74 | 261.37, 261.55, 261.31 | 1 | 6 |
| GW170817, IMRPhenomD_NRTidalv2 | 503.22, 503.33, 503.72 | 503.63, 503.32, 503.32 | 5 | 12 |

The evidence is not expected to be that of the sixth rung, since the likelihood now includes the uncertainty of the
calibration. The times are those of the whole analysis, excluding compilation.
