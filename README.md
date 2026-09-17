# Uncertainty-Aware Reconstruction of Wall-Bounded Turbulence from Imperfect PIV-like Measurements via Deep Quantile Regression

<p align="justify">
This repository contains the implementation associated with our work on
uncertainty-aware reconstruction of three-dimensional turbulent velocity
fields from imperfect two-dimensional PIV-like observations.

The framework follows three main steps:

1. Generation of experimental-like PIV observations from DNS data.
2. Restoration of the degraded 2D measurement using RestorationMAE.
3. Uncertainty-aware 2D-to-3D reconstruction using a Slice-Conditional U-Net.
</p>


## Synthetic PIV-like measurements

<p align="justify">
Fully resolved DNS fields are progressively degraded to emulate the dominant
information losses introduced by a correlation-based PIV measurement.
The objective is not to reproduce raw particle images or the complete optical
acquisition process. Instead, the degradation is applied directly to the
velocity fields through a sequence of deterministic and stochastic operators
designed to reproduce the main effects observed in experimental PIV data.
</p>

<p align="center">
  <img src="figures/piv_like_pipeline.png" width="900">
</p>

<p align="justify">
The synthetic measurement pipeline includes temporal averaging, finite depth
of correlation, spatial filtering and vector-grid reduction, additive
measurement noise, missing vectors, and a near-wall observability mask.
These operations are applied sequentially, since each degradation acts on the
output of the previous one. The resulting field therefore represents a
progressive loss of spatial, temporal, and observational information from the
original DNS snapshot.
Two measurement-quality regimes are considered, combining different levels of
missing vectors and measurement noise.
</p>

## Stage I — RestorationMAE

<p align="justify">
The first stage is formulated as a 2D restoration problem.
</p>

<p align="justify">
The input consists of a degraded three-component PIV-like velocity field
together with a binary observation mask indicating which spatial locations are
available and which are missing. The task therefore goes beyond conventional
super-resolution or inpainting: the observed information is simultaneously
coarse, incomplete, and affected by measurement degradation.
</p>  

<p align="justify">
The velocity field and observation mask are divided into non-overlapping
patches. The mask is used to distinguish visible and non-visible regions, and
only the visible velocity tokens are processed by the Transformer encoder.
This allows the encoder to construct a global representation from the
available measurement information.
</p>  

<p align="justify">
The complete token grid is then rebuilt by combining the encoded visible
tokens with learnable mask tokens at the missing locations. A Transformer
decoder reconstructs the full spatial representation, which is finally mapped
back to the velocity field through an unpatchify operation.
</p>

<p align="justify">
A residual convolutional refiner is applied after the Transformer decoder to
reduce discontinuities between neighbouring patches and improve local spatial
continuity.
</p>

<p align="justify">
Rather than returning a single deterministic field, RestorationMAE predicts
three conditional quantiles for each velocity component
</p>  

<p align="center">
  <img src="figures/RestorationMAE.png" width="900">
</p>

<p align="justify">
The median provides the central restored velocity field, while the lower and
upper quantiles describe the local uncertainty associated with the restoration.
These quantiles are subsequently used as the conditioning information for the
volumetric reconstruction stage.
</p>  

## Stage II — Slice-Conditional U-Net

<p align="justify">
The second stage lifts the restored two-dimensional mid-span plane into the
surrounding three-dimensional velocity field.
This is an intrinsically ill-posed 2D-to-3D reconstruction problem: multiple
volumetric flow configurations may be compatible with the same observed plane.
</p>  

<p align="center">
  <img src="figures/Slice-Conditional_UNet.png" width="900">
</p>

<p align="justify">
The target spanwise position is encoded and injected into the U-Net through
Feature-wise Linear Modulation (FiLM), allowing a single generator to predict
all spanwise slices.
The generator receives two conditioning signals.
The first is a 9-channel spatial tensor formed by stacking the three
RestorationMAE quantiles for the three velocity components. This tensor carries
both the restored flow information and the uncertainty associated with that
restoration.
</p>

<p align="justify">
The second is the normalized spanwise position of the target slice. The slice
coordinate is transformed through a sinusoidal positional encoding and a small
multilayer perceptron into a latent slice embedding.
This embedding is injected throughout the U-Net using Feature-wise Linear
Modulation (FiLM). As a result, the same convolutional generator can adapt its
internal feature maps to different spanwise locations and reconstruct all
slices using a single set of model parameters.
</p>  

<p align="justify">
The U-Net follows a multi-resolution encoder-decoder structure with skip
connections. FiLM conditioning is applied at every resolution level, allowing
the target slice position to influence both large-scale and local flow
features.
</p>

<p align="justify">
The output is again probabilistic rather than deterministic. For each velocity
component, the model predicts nine conditional quantiles 
</p>  

$$
\mathcal{A}_2 = 
\begin{bmatrix}
0.05, 0.10, 0.20, 0.40, 0.50, 0.60, 0.80, 0.90, 0.95
\end{bmatrix}
$$

<p align="justify">
The median is used as the central reconstructed slice, while the remaining
quantiles define the predictive uncertainty across the reconstructed volume.
</p>

### PatchGAN discriminator

<p align="justify">
A PatchGAN discriminator complements the Slice-Conditional U-Net during
training and encourages the median reconstruction to preserve realistic
small-scale turbulent structures.
</p>

<p align="center">
  <img src="figures/PatchDiscriminator.png" width="650">
</p>

<p align="justify">
The discriminator evaluates local spatial patches rather than assigning a
single realism score to the complete velocity field. It is conditioned on the
candidate velocity slice, the RestorationMAE conditioning tensor, and the
target spanwise position.
</p>

<p align="justify">
The discriminator is trained using a hinge objective with spectral
normalization. Importantly, the adversarial signal is applied only to the
median prediction.
</p>  

<p align="justify">
The outer quantiles are therefore learned exclusively through the
quantile-regression objective, preventing the adversarial loss from distorting
the interpretation and calibration of the predictive intervals.
</p>  

## Training

<p align="justify">
Both stages are optimized within the same training loop but use disjoint
parameter sets.
RestorationMAE is updated first using its 2D restoration objective. Its
predicted quantiles are then detached from the computational graph and stacked
into the conditioning tensor used by the Slice-Conditional U-Net.
The detachment prevents gradients from the volumetric reconstruction stage from
updating RestorationMAE. Consequently, the first stage is trained exclusively
to restore the degraded observation and quantify its uncertainty, while the
second stage learns to reconstruct the 3D field from the uncertain restored
representation actually produced by Stage I.
The Slice-Conditional U-Net is evaluated slice by slice across the spanwise
direction, and the complete reconstructed volume is assembled from the
individual conditional predictions.
</p>


<p align="center">
  <img src="figures/Training_loop.png" width="900">
</p>


## Uncertainty representation

<p align="justify">
Both reconstruction stages use Deep Quantile Regression to model aleatoric
uncertainty directly from the data.
Instead of prescribing a Gaussian or another parametric likelihood, the
networks predict conditional quantiles. This allows the estimated uncertainty
to adapt locally to asymmetric, heterogeneous, and potentially heavy-tailed
reconstruction errors.
Uncertainty from the first restoration stage is not discarded: its predicted
quantiles are explicitly passed to the volumetric generator and therefore
propagated into the final 3D prediction.
</p>



## Getting Started

### Repository structure
<p align="justify">
The main scripts required to reproduce the reconstruction framework are located in the `scripts/` directory:
</p>

```text
PIV2Flow-UQ/
├── figures/
├── scripts/
│   ├── Pre_Processing_Tool.py
│   └── RestorationMAE_SliceUNet2D_UQ.py
├── pyproject.toml
└── README.md
```
<p align="justify">
`Pre_Processing_Tool.py` generates the degraded PIV-like observations from the original three-dimensional flow fields, while `RestorationMAE_SliceUNet2D_UQ.py` contains the two-stage restoration and volumetric reconstruction framework.
</p>

### Installation

<p align="justify">
The code was developed and tested with Python 3.10.
</p>
  
<p align="justify">
Create a Python 3.10 virtual environment:
</p>
  
```bash
python3.10 -m venv .venv
```
<p align="justify">
Activate the environment:
</p>

```bash
source .venv/bin/activate
```

<p align="justify">
Install the required dependencies:
</p>
  
```bash
pip install -e .
```

<p align="justify">
All Python dependencies required by the reconstruction framework are specified in `pyproject.toml`.
</p>

## Data

<p align="justify">
Part of the dataset associated with this work is available through Figshare:
</p>
  
[https://doi.org/10.25452/figshare.plus.30636068](https://doi.org/10.25452/figshare.plus.30636068)

<p align="justify">
The original three-dimensional flow fields can be processed using the preprocessing pipeline provided in this repository to generate the PIV-like observations used as input to the reconstruction framework.
If additional data are required, or if further information about the data structure is needed, please contact me.
</p>
  
## Usage

### Generate PIV-like observations

<p align="justify">
PIV-like measurements can be generated from the original three-dimensional flow fields using:
</p>

```bash
python scripts/Pre_Processing_Tool.py
```
<p align="justify">
The preprocessing pipeline progressively degrades the original velocity fields through the measurement operators described above, producing the imperfect two-dimensional observations used as input to Stage I.
</p>

### Train the reconstruction framework

<p align="justify">
The complete two-stage reconstruction framework can be trained using:
</p>
  
```bash
python scripts/RestorationMAE_SliceUNet2D_UQ.py
```
<p align="justify">
The script trains:
</p>

<p align="justify">
1. the `RestorationMAE` model for uncertainty-aware restoration of the degraded two-dimensional observation;
2. the `Slice-Conditional U-Net` for uncertainty-aware reconstruction of the three-dimensional velocity field;
3. the `PatchGAN` discriminator used during training of the volumetric reconstruction stage.
</p>

<p align="justify">
Model checkpoints are saved during training and can subsequently be used for reconstruction and inference.
</p>

### Inference

<p align="justify">
Inference is performed using the trained model weights to reconstruct the three-dimensional velocity field from a PIV-like observation.
The corresponding inference utilities and pretrained model weights will be added to the repository.
</p>









    
