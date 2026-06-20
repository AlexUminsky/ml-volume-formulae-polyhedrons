# Machine Learning for Volume Formulae of Polyhedrons

This repository contains supplementary code for the term paper "Machine Learning for Volume Formulae of Polyhedrons".

The project studies sparse machine learning models for learning approximate formulae for the squared volume of octahedra from metric features. The code is based on the TetraOctaLasso project and extends it with controlled generators and experiments for orthogonal and skew axisymmetric octahedra.

## Main additions

The repository includes:

- generators for orthogonal axisymmetric octahedra;
- generators for skew axisymmetric octahedra;
- standalone experiments for axisymmetric subclasses;
- transfer experiments between general octahedra and skew axisymmetric octahedra;
- scripts for extracting selected Sparse ElasticNet coefficients;
- scripts for verifying the exact squared-volume formula for the skew axisymmetric subclass;
- selected result files used in the term paper.

## Installation

Create and activate a virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate

Install the package:

    python -m pip install --upgrade pip setuptools wheel
    pip install -e .

## Example commands

Run the skew axisymmetric octahedron experiment:

    python -m polytopes.experiments.skew_axisymmetric_octahedron --n 5000 --seed 42

Run the transfer experiment between general and skew axisymmetric octahedra:

    python -m polytopes.experiments.transfer_octahedron_skew_sparse --n-train 5000 --n-test 2000 --seed 42

Verify the exact formula for the skew axisymmetric subclass:

    python scripts/check_skew_axis_exact_formula.py

Extract selected Sparse ElasticNet coefficients:

    python scripts/extract_skew_axis_sparse_formula.py

## Attribution

The baseline implementation is based on the TetraOctaLasso project:

https://github.com/dimachine/TetraOctaLasso

Additional generators, experimental scripts and result extraction scripts were developed for the term paper.
