# Publishing on conda-forge

1. After a release is on PyPI, copy `conda/recipe.yaml` to `recipes/evalsuite-python/recipe.yaml` in a fork of
   [conda-forge/staged-recipes](https://github.com/conda-forge/staged-recipes).
2. Use the filled recipe attached to the GitHub release (`evalsuite_python-<version>.conda-recipe.yaml`), or run
   `python scripts/conda_recipe.py --pypi <version>`, which sets `version` and the sdist's `sha256` from PyPI.
3. Open the pull request; a conda-forge reviewer checks it (usually within days to a few weeks).
4. Once merged, conda-forge creates the `evalsuite-python-feedstock` repository with you as maintainer, and its
   bot opens a pull request automatically for every new PyPI release.

Users then install with `conda install -c conda-forge evalsuite-python`.
