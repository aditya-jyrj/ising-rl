# Ising Models and MNIST Classification

This repository contains my work under the guidance of Dr Misaki Ozawa for *Research Intensive Track I*, a credit-bearing research project undertaken during my exchange at Université Grenoble Alpes.

The folders contain Jupyter notebooks explaining the relevant physics and machine learning concepts. Some also contain Python scripts for computationally intensive tasks, such as dataset generation and model training across different parameter values.

## Repository Structure

- **`ising/`** — My initial implementation of the Metropolis Monte Carlo algorithm for the Ising model, where spins can point up or down. Includes simulations to determine the critical temperature.

- **`xy/`** — Extends the previous work to the XY model, where spins can point in any direction.

- **`structure_factor/`** — Further testing and validation of the structure factor calculation for the XY model. The `utils` package is largely identical to that in `xy/`, except for the temperature convention.

- **`logistic_regression/`** — Implementation of logistic regression for MNIST digit classification, including mathematical derivations.

- **`main/`** — The main project, which uses Ising simulations to generate features for MNIST classification. Each 28 × 28 MNIST image defines a magnetic field acting on a 28 × 28 Ising lattice. After equilibration, the structure factor is calculated from sampled spin configurations and used to train a logistic regression classifier to predict the original digit. The parameters $\beta J$ (spin-spin interaction strength) and $\beta\alpha$ (magnetic field strength) are varied to study their effects on classification accuracy. This folder contains explanations of the methods, dataset generation, model training, and accuracy heatmaps.

- **`combined/`** — Extends `main/` by training logistic regression on both the original MNIST pixels and the corresponding structure factors, rather than structure factors alone.

## Main Results

Three logistic regression approaches are compared:

| Input features | Test accuracy |
|---|---:|
| MNIST pixels only (baseline) | 91.82% |
| Ising structure factors only | 85.1% |
| MNIST pixels + structure factors | 95.4% |

Combining the original pixels with the structure factors improves test accuracy by approximately **3.6 percentage points** over the baseline. This suggests that structure factors provide useful additional information about spatial relationships in the images.