# Uncertainty-Aware Reconstruction of Wall-Bounded Turbulence from 
# Imperfect PIV-like Measurements via Deep Quantile Regression

This repository contains the implementation associated with our work on
uncertainty-aware reconstruction of three-dimensional turbulent velocity
fields from imperfect two-dimensional PIV-like observations.

The framework follows three main steps:

1. Generation of experimental-like PIV observations from DNS data.
2. Restoration of the degraded 2D measurement using RestorationMAE.
3. Uncertainty-aware 2D-to-3D reconstruction using a Slice-Conditional U-Net.



## Synthetic PIV-like measurements

Fully resolved DNS fields are progressively degraded to emulate the 
dominant information losses introduced by correlation-based PIV.

<p align="center">
  <img src="figures/piv_like_pipeline.png" width="900">
</p>

## Stage I — RestorationMAE

The first stage restores a clean 2D velocity slice from an incomplete and
degraded PIV-like observation.

<p align="center">
  <img src="figures/RestorationMAE.png" width="900">
</p>

RestorationMAE predicts the conditional quantiles

\[
q_{0.1}, \qquad q_{0.5}, \qquad q_{0.9},
\]

providing both a central reconstruction and a local estimate of restoration
uncertainty.

