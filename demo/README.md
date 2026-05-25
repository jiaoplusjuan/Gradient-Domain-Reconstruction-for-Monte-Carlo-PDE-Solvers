# 2D Demo

This folder contains a lightweight 2D demo for **Gradient-Domain Reconstruction for Monte Carlo PDE Solvers**. The demo is built on top of the original Zombie 2D demo structure, but the main configuration for our method is:

```bash
./demo/demo ../demo/model_problems/engine/gdrwos.json
```

Run it from the `build` directory after compiling the project:

```bash
mkdir build
cd build
cmake ..
make -j4
./demo/demo ../demo/model_problems/engine/gdrwos.json
```

Results are written to:

```text
demo/model_problems/engine/solutions/
```

## Available Configs

The demo is controlled by JSON files under `demo/model_problems/`.

```text
demo/model_problems/engine/gdrwos.json   # our gradient-domain reconstruction demo
demo/model_problems/engine/wost.json     # Walk on Stars baseline
demo/model_problems/engine/bvc.json      # Boundary Value Caching baseline
demo/model_problems/engine/rws.json      # reverse WoSt baseline
demo/model_problems/nautilus/wos.json    # Walk on Spheres example
```

You can also run the baselines from the `build` directory:

```bash
./demo/demo ../demo/model_problems/engine/wost.json
./demo/demo ../demo/model_problems/engine/bvc.json
./demo/demo ../demo/model_problems/engine/rws.json
./demo/demo ../demo/model_problems/nautilus/wos.json
```

## JSON Structure

Each JSON file has three main sections:

```json
{
  "solverType": "gdrwos",
  "solver": {
    "nWalks": 128,
    "maxWalkLength": 1024
  },
  "modelProblem": {
    "geometry": "demo/model_problems/engine/data/geometry.obj",
    "isReflectingBoundary": "demo/model_problems/engine/data/is_reflecting_boundary.pfm",
    "absorbingBoundaryValue": "demo/model_problems/engine/data/absorbing_boundary_value.pfm",
    "reflectingBoundaryValue": "demo/model_problems/engine/data/reflecting_boundary_value.pfm",
    "sourceValue": "demo/model_problems/engine/data/source_value.pfm"
  },
  "output": {
    "solutionFile": "demo/model_problems/engine/solutions/gradient.pfm",
    "gridRes": 256,
    "csvFilename": "demo/model_problems/engine/solutions/gradient.csv"
  }
}
```

`solverType` selects the solver, `solver` stores Monte Carlo parameters, `modelProblem` points to geometry and texture inputs, and `output` controls saved results.

## Model Problem Assets

The engine example uses:

```text
geometry.obj
is_reflecting_boundary.pfm
absorbing_boundary_value.pfm
reflecting_boundary_value.pfm
source_value.pfm
```

If you create a new 2D model problem, export the boundary as SVG/OBJ and provide matching boundary/source textures. The helper script `demo/model_problems/svg2obj.py` can convert SVG geometry to OBJ.
