# Cosmological parameter estimation from 2D density maps

How much can we learn about cosmology from a simulated density map? This project
compares a Random Forest that sees the distribution of pixel values with a
convolutional neural network (CNN) that also sees their spatial arrangement.
The five targets are $\Omega_m$, $\Omega_b$, $h$, $n_s$, and $\sigma_8$.

![Quijote density map with pixel coordinates and a density color scale](figures/density_map.png)

*Example Quijote density map at $z = 0$. The axes show pixel coordinates. Brighter colors indicate higher field values.*

## Random Forest validation results

Each forest used 50 histogram bins per full map. Bin edges were shared across
simulations and set using training values. The log version applied `log1p` to
the pixels before histogramming. Both runs used 1,215 training simulations and
the same 304 validation simulations.

| Parameter | Raw $R^2$ | Log $R^2$ | Raw MAE | Log MAE |
| :-------- | ---------: | ---------: | ------: | ------: |
| $\Omega_m$ | 0.4771 | 0.6231 | 0.0686 | 0.0580 |
| $\Omega_b$ | −0.1246 | −0.0145 | 0.0106 | 0.0102 |
| $h$ | −0.1037 | 0.0039 | 0.0982 | 0.0941 |
| $n_s$ | 0.0114 | 0.1529 | 0.0946 | 0.0880 |
| $\sigma_8$ | 0.9328 | 0.9848 | 0.0231 | 0.0106 |

The log histograms improved both metrics for all five parameters on validation.
The improvement was especially clear for $\sigma_8$, where MAE fell from 0.0231
to 0.0106. The $R^2$ for $\Omega_b$ remained below zero, meaning the forest had
higher squared error than predicting the validation mean. The numerical results are
available in [random_forest_validation.csv](results/random_forest_validation.csv).

## CNN experiment

The baseline CNN adapts the architecture of Pan et al. (2020) to 2D density maps.
Each 256 × 256 map is divided into sixteen 64 × 64 patches. Three convolutional
blocks extract spatial features, and dense layers predict five parameters per
patch. We average the sixteen predictions to score each simulation once. The raw
and log CNNs use the same simulation split as the forest. CNN validation results
and the final test comparison are pending.

## Data

Inputs are 256 × 256 maps at $z = 0$ from the Quijote Latin hypercube, with five
cosmological parameters per simulation. The expected local layout is:

```text
data/
    latin_hypercube_params.txt
    2D density fields data/
        <simulation_id>/
            df_z=0.npy
```

Use the official parameter table and preserve the original numeric simulation
folder names. Quijote documents access to its simulation data and the procedure
for projecting a 3D field into 2D. [Parameter table](https://github.com/franciscovillaescusa/Quijote-simulations/blob/master/latin_hypercube/latin_hypercube_params.txt)
· [Data access](https://quijote-simulations.readthedocs.io/en/latest/access.html)
· [Density fields](https://quijote-simulations.readthedocs.io/en/latest/df.html#id2)

The Quijote `df.py` recipe for the Latin hypercube uses Cloud in Cell mass
assignment on a 256³ grid, divides by the full cube mean and subtracts one,
then averages the first five planes along the projection axis. The match
between maps regenerated from this recipe and the maps used for these results
still needs verification.

## Project files

| Path | Contents |
| :--- | :--- |
| `notebooks/density_fields.ipynb` | Main Colab workflow, pending the cleaned export |
| [requirements.txt](requirements.txt) | Python dependencies for a local run |
| [results/random_forest_validation.csv](results/random_forest_validation.csv) | Random Forest validation metrics |

## References

- Pan et al. (2020). [Cosmological parameter estimation from large-scale structure deep learning](https://doi.org/10.1007/s11433-020-1586-3).
- Villaescusa-Navarro et al. (2020). [The Quijote Simulations](https://doi.org/10.3847/1538-4365/ab9d82).
