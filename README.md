# Haploblock Genotype-Phenotype Model

Implementation of the model from:

"Decoding Complex Genotype-Phenotype Interactions by Discretizing the Genome" (Kubica et al., 2025)

## Overview

This project implements a haploblock-based model for genotype-phenotype prediction using binary genomic representations.

Model:

y_i = β₀ + Σ_h α_ih (x_ihᵀ U_h)

## Features

- PyTorch implementation
- Scalable attention-based variant
- Modular and extensible design

## Installation

pip install -r requirements.txt

## Usage

python scripts/train_model.py

## Data format

X: (N, H, d)  
y: (N,)
