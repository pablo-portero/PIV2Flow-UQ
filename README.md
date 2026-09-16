# Uncertainty-Aware Reconstruction of Wall-Bounded Turbulence from Imperfect PIV-like Measurements via Deep Quantile Regression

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

$$
q_{0.1}, \qquad q_{0.5}, \qquad q_{0.9}, 
$$

providing both a central reconstruction and a local estimate of restoration
uncertainty.



## Stage II — Slice-Conditional U-Net

The restored 2D plane and its uncertainty are used to reconstruct the
surrounding three-dimensional velocity field.

<p align="center">
  <img src="figures/Slice-Conditional_UNet.png" width="900">
</p>

The target spanwise position is encoded and injected into the U-Net through
Feature-wise Linear Modulation (FiLM), allowing a single generator to predict
all spanwise slices.


### PatchGAN discriminator

<p align="center">
  <img src="figures/PatchDiscriminator.png" width="650">
</p>

The adversarial objective is applied only to the median prediction to promote
realistic small-scale turbulent structures while preserving the interpretation
of the outer quantiles.

## Deep Quantile Regression

Uncertainty is represented directly through conditional quantiles rather than
through a prescribed parametric distribution.

RestorationMAE predicts

$$
\mathcal{A}_1 = \{0.1,\,0.5,\,0.9\},
$$

which provide a compact description of the restored-plane uncertainty.

The Slice-Conditional U-Net predicts

$$
\mathcal{A}_2 =
\{0.05,\,0.10,\,0.20,\,0.40,\,0.50,\,0.60,\,0.80,\,0.90,\,0.95\}.
$$

The median provides the central reconstruction, while the remaining quantiles
describe the associated predictive uncertainty. 
No Gaussian or other parametric distribution is imposed on the reconstruction
error.


## Training

<p align="center">
  <img src="figures/training_loop.png" width="900">
</p>

Both stages are optimized within the same training loop using disjoint
parameter sets.

The RestorationMAE quantiles are detached before being passed to the
Slice-Conditional U-Net, preventing gradients from the volumetric stage from
updating the restoration network.
