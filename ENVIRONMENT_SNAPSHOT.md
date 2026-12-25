<!-- hhemt:repo-internal exempt=prose -->

# Environment Snapshot Documentation

This directory contains versioned snapshots of the TRITON-SWMM_toolkit environment to ensure reproducible installations across different machines and teams.

## Files Included

### 1. `environment-lock.yaml`
**Purpose:** Complete conda environment snapshot with all packages pinned to exact versions

**Contents:** 
- All conda packages (from conda-forge and bioconda channels)
- All pip packages installed in the environment
- Exact build strings for reproducible binary compatibility

**Best For:**
- Sharing with team members using conda
- Ensuring identical environments across different machines
- Long-term version tracking and reproducibility

## How to Use These Files

### Option 1: Recreate Environment from `environment.yaml` (RECOMMENDED)

Provision from the spec and apply the two `--no-deps` post-create steps. Do NOT create from the lock — see the warning below.

> [!WARNING]
> **Do NOT create an environment from `environment-lock.yaml`.** A `conda env export`
> lock records *observed state*, not a solvable spec, and conda still runs its `pip:`
> block on create — which re-triggers the very downgrade the pins were meant to prevent
> (pip satisfies `swmmio`'s `pyswmm<2.0` cap by uninstalling the conda `pyswmm 2.0.1`).
> `environment.yaml` is the provisioning path; the lock is an *inspection* snapshot.
> Enforced by `scripts/check_env_lock_consistency.py`.

#### Fresh Installation:
```bash
# Clean slate - remove old environment if it exists
conda deactivate
conda env remove -n hhemt

# Create environment from the SPEC (not the lock)
conda env create -f environment.yaml

# Activate the environment
conda activate hhemt

# Both post-create steps are REQUIRED (see docs/how-to/installation.md)
pip install --no-deps "swmm-toolkit==0.15.5" "pyswmm==2.1.0" "swmmio==0.8.2"
pip install -e . --no-deps
```

#### Using on HPC systems (with module system):
```bash
# Load your conda/mamba module
module load miniforge  # or conda/mamba module on your system

# Create environment from the SPEC (not the lock)
conda env create -f environment.yaml

# Activate
conda activate hhemt

pip install --no-deps "swmm-toolkit==0.15.5" "pyswmm==2.1.0" "swmmio==0.8.2"
pip install -e . --no-deps
```

### Option 2: Update Existing Environment

If you already have the environment and just want to update it:

```bash
# Activate your existing environment
conda activate hhemt

# Update to match the SPEC (not the lock — see the warning above)
conda env update -f environment.yaml --prune

# Re-apply the two --no-deps post-create steps
pip install --no-deps "swmm-toolkit==0.15.5" "pyswmm==2.1.0" "swmmio==0.8.2"
pip install -e . --no-deps
```

## Version Information

**Environment Created:** December 5, 2026
**Python Version:** 3.11.18
**Key Packages:**
- snakemake: 9.17.0
- numpy: 1.26.4
- scipy: 1.17.1
- matplotlib: 3.11.2
- xarray: 2026.9.0
- dask: 2026.11.0
- geopandas: 1.1.4
- netcdf4: 1.7.5
- And many more (see environment-lock.yaml for complete list)

**What this snapshot does not contain:** it records an environment built from `environment.yaml` with the user site disabled (`PYTHONNOUSERSITE=1`), then the three SWMM pins and the project installed without dependencies, plus `griffelib` 2.0.2 for the documentation tests. The `docs` and `test` extras of `pyproject.toml` are not installed, so the documentation build stack (`mkdocs`, `mkdocs-material`, `mkdocstrings` and their dependencies) is absent. `uv.lock` is the record of that stack, and the automated checks install it from there.

**Known findings of this snapshot:** `pip check` reports two mismatches. `swmm-toolkit` 0.15.5 declares `aenum==3.1.11` while the environment holds `aenum` 3.1.17, a mismatch the documented no-dependencies install carries by design. `virtualenv` 21.16.0 declares `packaging>=26.3` while the environment holds `packaging` 25.0.

## Troubleshooting

### Issue: "CondaError: Could not solve for environment"
This can occur if your system or channels have conflicts. Try:
```bash
conda env create -f environment.yaml --strict-channel-priority
```

### Issue: "Packages not available on my platform"
The lock file may have been created on Linux. If you're on macOS or Windows, you may need to:
1. Use the original `environment.yaml` instead
2. Let conda resolve the dependencies for your platform:
```bash
conda env create -f environment.yaml
```

### Issue: Channel not found
Ensure you have the correct channels configured:
```bash
conda config --add channels conda-forge
conda config --add channels bioconda
```

## Updating the Environment Snapshot

When you install new packages or update existing ones in your environment, regenerate the lock file:

```bash
# With conda
conda env export -n hhemt > environment-lock.yaml
```

> [!IMPORTANT]
> A raw `conda env export` re-poisons the lock with three artifacts that
> `scripts/check_env_lock_consistency.py` will reject (run it after every re-export):
>
> - `- hhemt==<version>` in the `pip:` block — the editable project install. It is
>   un-findable on PyPI and aborts `conda env create`. **Delete it.**
> - `- swmmio==<version>` in the `pip:` block — conda installs the whole `pip:` block
>   with a single `pip install -U -r`, so ANY swmmio spec there joins one resolve that
>   can displace conda-installed packages. The guard refuses it at every version, not
>   just the one currently installed. **Delete it** (swmmio is installed post-create
>   with `--no-deps`). Historically the concrete harm was swmmio 0.8.5, whose
>   `pyswmm<2.0` cap downgraded the conda `pyswmm 2.0.1` to `1.5.1`.
> - `prefix: /home/...` — leaks a machine-local path. **Delete it.**
>
> Also drop the `defaults` channel if the export adds it; this project is conda-forge only.

Then commit both files to version control to track environment changes over time.

## Best Practices

1. **Local and HPC provisioning:** use `environment.yaml` (plus the two `--no-deps` post-create steps) for local workstation, cluster and Docker environments. `environment-lock.yaml` is an *inspection snapshot* of a known-good env, NOT a portable lockfile: it is single-platform, and creating from it still runs its `pip:` block. CI's D and H gates use `uv.lock` for Python packages instead, as described below.
2. **Track Versions:** Commit lock files to git to track when dependencies changed
3. **Test After Updates:** Test your code after updating the environment
4. **Document Changes:** When updating, add a note about what changed and why
5. **Keep Original Files:** Keep the original `environment.yaml` as a reference for flexible installations

## For CI/CD Pipelines

The D gate (`test.yml`), memory-budget job and determinism rerun use
`astral-sh/setup-uv` and `uv sync --locked --extra test --extra docs`, then run
their Python tools through `uv run --no-sync`. The docs extra is required for
test collection. The only unlocked install is the dispatch-only diagnostic arm
with a non-empty `constraints` input: it creates a fresh environment and installs
the subject with `uv pip install -e ".[test,docs]" --constraint "$CONSTRAINTS"`.

The H gate (`compile-tests.yml`) provisions only Python and native build tools
from `environment-toolchain.yaml`, then installs its Python graph from the same
`uv.lock` into the active conda environment. Neither `environment.yaml` nor
`environment-lock.yaml` provisions D or H; their local/cluster consistency guard
remains in place. Only the developer regenerates `uv.lock`; dependency changes
without a matching lock update fail `uv sync --locked`.

```yaml
- name: Create toolchain environment
  uses: conda-incubator/setup-miniconda@v3
  with:
    activate-environment: hhemt
    environment-file: environment-toolchain.yaml
    auto-activate-base: false
    conda-remove-defaults: "true"
- uses: astral-sh/setup-uv@v6
- name: Install locked Python graph into the active environment
  shell: bash -el {0}
  run: uv sync --locked --active --extra test
```

Or for Docker:

```dockerfile
RUN conda env create -f environment.yaml
RUN conda run -n hhemt pip install --no-deps "swmm-toolkit==0.15.5" "pyswmm==2.1.0" "swmmio==0.8.2"
RUN conda run -n hhemt pip install -e . --no-deps
RUN echo "conda activate hhemt" >> ~/.bashrc
```

## Questions?

If you have issues recreating the environment, check:
1. Your conda/mamba version is up to date: `conda --version`
2. You have sufficient disk space (several GB may be needed)
3. Your network connection is stable (many packages to download)
4. Channels are properly configured: `conda config --show channels`

For more help, refer to the project documentation or open an issue on GitHub.
