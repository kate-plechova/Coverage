# Coverage

Code for directional HLA donor coverage optimization.

## Repository structure

- `src/` - graph construction, matching logic, greedy/random optimization, and Cython cores
- `scripts/` - command-line runner
- `config/` - base and scenario configuration files

Raw donor and patient datasets are not included in this repository. Users should provide compatible input files locally.

## Installation

The matching code is written in Cython and C++, so the build needs a C++17 compiler with OpenMP support, such as `g++`. Cython itself is installed from `requirements.txt`. Conda is optional: use either of the options below, then build the extensions.

### Option 1: pip and a system compiler

Check that a compiler is available:

    g++ --version

If it is missing, install it (on Debian or Ubuntu: `sudo apt install g++`). Then create an environment and install the dependencies:

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

### Option 2: conda

This option also installs the compiler, so it does not need administrator rights:

    conda create -n coverage -c conda-forge python=3.12 cxx-compiler
    conda activate coverage
    pip install -r requirements.txt

### Build the extensions

With the environment active, run from the repository root:

    python src/setup_lol_unified.py build_ext --inplace

Both options were tested on Linux.

## Quick test with synthetic data

A small synthetic HLA dataset is included in:

    examples/synthetic_hla.csv

It can be used to verify that the repository is installed correctly and that the coverage pipeline runs without access to the restricted study datasets.

Example:

    python -m scripts.run_coverage single \
      --donors examples/synthetic_hla.csv \
      --patients examples/synthetic_hla.csv \
      --scenario HvG \
      --mismatch-limit 3 \
      --coverage 80 \
      --method both

The same synthetic file can also be used with `scenario1`, `scenario2`, and `GvH`.

The synthetic dataset is provided only for testing and demonstration. It does not represent the study populations or reproduce the manuscript results.

## Available scenarios

The runner currently supports:

- `scenario1`
- `scenario2`
- `HvG`
- `GvH`

`scenario1` and `scenario2` use their predefined scenario-specific matching rules.

`HvG` and `GvH` use total HLA mismatch limits. For these scenarios, the mismatch threshold can be set with:

    --mismatch-limit N

## Available methods

The following optimization modes are available:

- `greedy`
- `random`
- `both`

## Single-scenario runs

### Scenario 1 - greedy

    python -m scripts.run_coverage single \
      --donors path/to/donors.csv \
      --patients path/to/patients.csv \
      --scenario scenario1 \
      --coverage 80 \
      --method greedy

### Scenario 1 - random

    python -m scripts.run_coverage single \
      --donors path/to/donors.csv \
      --patients path/to/patients.csv \
      --scenario scenario1 \
      --coverage 80 \
      --method random

### Scenario 1 - greedy and random

    python -m scripts.run_coverage single \
      --donors path/to/donors.csv \
      --patients path/to/patients.csv \
      --scenario scenario1 \
      --coverage 80 \
      --method both

The same syntax can be used for `scenario2` by replacing:

    --scenario scenario1

with:

    --scenario scenario2

## HvG runs

Example with a total mismatch limit of 3:

    python -m scripts.run_coverage single \
      --donors path/to/donors.csv \
      --patients path/to/patients.csv \
      --scenario HvG \
      --mismatch-limit 3 \
      --coverage 80 \
      --method greedy

Random:

    python -m scripts.run_coverage single \
      --donors path/to/donors.csv \
      --patients path/to/patients.csv \
      --scenario HvG \
      --mismatch-limit 3 \
      --coverage 80 \
      --method random

Both:

    python -m scripts.run_coverage single \
      --donors path/to/donors.csv \
      --patients path/to/patients.csv \
      --scenario HvG \
      --mismatch-limit 3 \
      --coverage 80 \
      --method both

## GvH runs

Example with a total mismatch limit of 3:

    python -m scripts.run_coverage single \
      --donors path/to/donors.csv \
      --patients path/to/patients.csv \
      --scenario GvH \
      --mismatch-limit 3 \
      --coverage 80 \
      --method greedy

Random:

    python -m scripts.run_coverage single \
      --donors path/to/donors.csv \
      --patients path/to/patients.csv \
      --scenario GvH \
      --mismatch-limit 3 \
      --coverage 80 \
      --method random

Both:

    python -m scripts.run_coverage single \
      --donors path/to/donors.csv \
      --patients path/to/patients.csv \
      --scenario GvH \
      --mismatch-limit 3 \
      --coverage 80 \
      --method both

## Multi-scenario runs

A common donor set can be optimized across several scenarios.

### Greedy

    python -m scripts.run_coverage multi \
      --donors path/to/donors.csv \
      --patients path/to/patients.csv \
      --include scenario1 scenario2 HvG GvH \
      --mismatch-limit 3 \
      --coverage 80 \
      --method greedy

### Random

    python -m scripts.run_coverage multi \
      --donors path/to/donors.csv \
      --patients path/to/patients.csv \
      --include scenario1 scenario2 HvG GvH \
      --mismatch-limit 3 \
      --coverage 80 \
      --method random

### Greedy and random

    python -m scripts.run_coverage multi \
      --donors path/to/donors.csv \
      --patients path/to/patients.csv \
      --include scenario1 scenario2 HvG GvH \
      --mismatch-limit 3 \
      --coverage 80 \
      --method both

The list passed to `--include` can contain any subset of:

    scenario1 scenario2 HvG GvH

For example:

    python -m scripts.run_coverage multi \
      --donors path/to/donors.csv \
      --patients path/to/patients.csv \
      --include scenario1 HvG GvH \
      --mismatch-limit 2 \
      --coverage 90 \
      --method greedy

## Coverage target

The desired target coverage is specified with:

    --coverage N

For example:

    --coverage 80

requests an 80% coverage target.

If the target is not reachable under the selected matching rules, the algorithm may terminate below the requested coverage after exhausting useful donor candidates.

## Output

Generated outputs are written under:

    runs/

Each run stores its configuration and summary together with method-specific output files.

Typical files include:

    run_config.json
    summary.json
    run.log
    greedy.csv
    random.csv

The exact output directory depends on the input dataset, scenario, coverage target, mismatch limit, and selected method.

## Data availability

The donor and patient genotype datasets used in the study are not distributed with this repository because they are subject to data-access restrictions.

Users should provide their own locally available datasets in the expected input format.
