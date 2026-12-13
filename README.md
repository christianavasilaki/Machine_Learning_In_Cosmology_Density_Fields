# Cosmological Parameter Estimation from 2D Density Maps

## Project Overview

How much can we learn about cosmology from a simulated density map?

This project investigates the use of machine learning to estimate cosmological parameters from simulated matter density fields. We compare traditional statistical representations with features learned by convolutional neural networks (CNNs) and investigate whether combining these approaches improves parameter estimation.

The five cosmological parameters considered are:

| Parameter | Physical meaning |
| :--- | :--- |
| $\Omega_m$ | Matter density fraction |
| $\Omega_b$ | Baryon density fraction |
| $h$ | Dimensionless Hubble parameter |
| $n_s$ | Scalar spectral index of primordial fluctuations |
| $\sigma_8$ | Amplitude of matter fluctuations |

The project is implemented in Python using PyTorch, scikit-learn, NumPy, pandas and Matplotlib.

**[Read the full report (PDF)](report.pdf)**

## Dataset

The data are obtained from the Quijote simulations, a suite of cosmological simulations designed to investigate the relationship between cosmological parameters and the large scale structure of the Universe.

We use 1,899 readable matter density maps from the standard Latin hypercube dataset at redshift $z=0$. Each map contains 256 × 256 pixels and is associated with five cosmological parameter values.

![Example Quijote density map](figures/density_map.png)

*Example Quijote density map at redshift $z=0$. Brighter colours indicate higher density values.*

For the CNN experiments, each map is divided into sixteen nonoverlapping patches of 64 × 64 pixels. The dataset is partitioned at the simulation level to prevent information leakage between patches originating from the same density map.

| Subset | Simulations | Density patches |
| :--- | ---: | ---: |
| Training | 1,215 | 19,440 |
| Validation | 304 | 4,864 |
| Test | 380 | 6,080 |
| Total | 1,899 | 30,384 |

The same simulation partition is used throughout the model comparisons.

## Methodology

### Random Forest Baseline

A random forest regressor is trained on histograms of density values computed from the complete maps. This establishes how much cosmological information can be recovered from the distribution of pixel values without accounting for their spatial arrangement.

We investigate different histogram resolutions, logarithmic transformations and target standardisation. The selected baseline uses logarithmically transformed density values with 100 histogram bins.

### Convolutional Neural Networks

The baseline CNN adapts the architecture proposed by Pan et al. (2020) to two dimensional density patches. Three convolutional blocks extract spatial features, followed by fully connected layers predicting the five cosmological parameters.

The CNN experiments investigate:

- Input transformations and target standardisation.
- Learning rate and weight decay optimisation.
- ReLU, LeakyReLU and GELU activation functions.
- Residual CNN architectures with different depths.
- Transfer learning using a frozen ResNet18 pretrained on ImageNet.

For evaluation, the sixteen patch predictions are averaged to obtain one prediction per simulation.

### Physically Motivated Summary Statistics

To investigate the predictive information contained in conventional statistical descriptions of the density field, we compute three representations from the complete density maps:

- Logarithmic density histogram.
- Two point correlation function.
- Radially averaged two dimensional power spectrum.

Their individual predictive performance is evaluated using random forest regressors.

### Combining CNN and Physical Features

Motivated by the work of Lazanu (2021), we investigate whether statistical descriptions of the density field complement the features learned by the CNN.

The trained CNN is used as a frozen feature extractor, producing a vector of 32 features for each density patch. These vectors are averaged across the sixteen patches and concatenated with summary statistics computed from the complete density map. A separate fully connected regression head predicts the cosmological parameters from the combined representation.

The best performing configuration combines the learned CNN features with the logarithmic power spectrum, bringing together information about local structures and fluctuations across the complete density field.

## Results

The selected models are evaluated on an independent test set of 380 simulations using the coefficient of determination ($R^2$) and mean absolute error (MAE). Overall model performance is assessed using the equally weighted mean of the five individual $R^2$ scores.

### Final Test Performance

| Model | $\Omega_m$ | $\Omega_b$ | $h$ | $n_s$ | $\sigma_8$ | Mean $R^2$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN + full log power | **0.7216** | 0.0064 | **0.1045** | **0.3398** | 0.9813 | **0.4307** |
| CNN only simulation head | 0.6712 | **0.0231** | 0.0831 | 0.2204 | **0.9862** | 0.3968 |
| Tuned ReLU patch CNN | 0.6574 | 0.0213 | 0.0840 | 0.2037 | 0.9686 | 0.3870 |
| Untuned patch CNN | 0.6578 | 0.0207 | 0.0674 | 0.2082 | 0.9551 | 0.3818 |
| Logarithmic histogram random forest | 0.5807 | −0.0169 | 0.0225 | 0.1556 | 0.9856 | 0.3455 |

[View predicted versus true cosmological parameters (PDF)](figures/cnn_full_log_power_test_scatter.pdf)

*Predicted versus true cosmological parameter values for the combined CNN and logarithmic power spectrum model on the independent test simulations.*

### Key Findings

- The distribution of density values alone provides accurate estimates of $\sigma_8$.
- Learning spatial features improves the recovery of $\Omega_m$ and $n_s$ compared with the histogram baseline.
- Combining CNN features with the logarithmic power spectrum provides the best overall predictive performance, particularly improving the estimation of $n_s$.
- Target standardisation has a greater impact on CNN performance than increasing architectural complexity under the configurations investigated.
- The recovery of $\Omega_b$ and $h$ remains limited, motivating further investigation of alternative data representations and model architectures.

The complete experimental comparisons, physical interpretation and limitations are presented in the scientific report and accompanying notebook.

## Repository Structure

| File or directory | Description |
| :--- | :--- |
| [Density_Fields_CNN.ipynb](Density_Fields_CNN.ipynb) | Data preprocessing, model training and evaluation workflow |
| [report.pdf](report.pdf) | Scientific report presenting the methodology, results and conclusions |
| [requirements.txt](requirements.txt) | Python dependencies |
| [splits/](splits/) | Original simulation partition for reproducibility |
| [figures/](figures/) | Selected visualisations |

## Reproducing the Experiments

### Python Environment

The notebook is designed to run in Google Colab. A GPU is recommended for training the neural networks.

For a local Python environment, install the required dependencies using:

```bash
pip install -r requirements.txt
```

### Data Access

The simulation data are not included in this repository due to their size. They can be obtained from the official Quijote simulation resources:

- [Cosmological parameter table](https://github.com/franciscovillaescusa/Quijote-simulations/blob/master/latin_hypercube/latin_hypercube_params.txt)
- [Quijote data access](https://quijote-simulations.readthedocs.io/en/latest/access.html)
- [Density field documentation](https://quijote-simulations.readthedocs.io/en/latest/df.html)

The expected dataset structure is:

```text
data/
    latin_hypercube_params.txt
    2D density fields data/
        <simulation_id>/
            df_z=0.npy
```

Preserve the original numerical simulation identifiers to ensure that each density map is matched with its corresponding cosmological parameters.

### Reproducing the Simulation Split

The original training, validation and test partition is provided in [simulation_splits.csv](splits/simulation_splits.csv).

Configure the data and output paths in the notebook and use the provided simulation partition to reproduce the reported experimental setup. Preprocessing statistics are calculated exclusively from the training simulations, and the independent test simulations are reserved for the final evaluation.

## Future Work

Potential extensions include investigating CNN architectures capable of learning information across multiple spatial scales, jointly training the CNN and physical feature regression components, and incorporating higher order statistics. Additional experiments using density fields at different redshifts, higher spatial resolutions or three dimensional representations could help determine whether more information about poorly recovered cosmological parameters can be extracted.

Extending the current point estimation approach to probabilistic inference would also allow parameter uncertainties and degeneracies to be characterised.

## References

1. Villaescusa-Navarro et al. (2020). [The Quijote Simulations](https://doi.org/10.3847/1538-4365/ab9d82).

2. Pan et al. (2020). [Cosmological parameter estimation from large-scale structure deep learning](https://doi.org/10.1007/s11433-020-1586-3).

3. Lazanu, A. (2021). [Extracting cosmological parameters from N-body simulations using machine learning techniques](https://doi.org/10.1088/1475-7516/2021/09/039).

4. Verde, L. (2008). [A practical guide to Basic Statistical Techniques for Data Analysis in Cosmology](https://arxiv.org/abs/0712.3028).

## License

The original code in this repository is licensed under the
[MIT License](LICENSE).

The report is not covered by this licence.
The Quijote simulation data remain subject to their
original terms of use.
