# HyperSolar：Learning Cloud Dynamics through Hypergraph for Joint Regional and Point Solar Irradiance Forecasting ![Hypergraph](./asset/hypersolar-badge.svg)

This is the Pytorch implementation of the paper "HyperSolar: Learning Cloud Dynamics through Hypergraph for Joint Regional
and Point Solar Irradiance Forecasting". In this paper, we propose a novel solar irradiance prediction method on both regional and point scale based on hypergraph architecture.

The motivation of HyperSolar is to capture both spatial context and local patterns and enables message passing across two scales in order to conduct joint predictions.

### 🔍 Comparison of multi-modal and baseline models 

![Baselines](./asset/compare_baselines.png)

### Architecture

![Architecture](./asset/SMF-CVPR-ARCHITECTURE_01.png)

This structure aligned satellite and NWP context features and observed irradiance histories form the input state; regional and local representations are used to produce forecast queries; hypergraph interactions exchange information across regional and station nodes; and a conditional residual diffusion branch represents forecast uncertainty. Clear-sky geometry is used to form CSI-based predictions and reconstruct GHI.

**Cloud Dynamics Encoder (CDE)** and **Hypergraph Message Passing Module (HMPM)** are shown in the next following figures:

![Cloud_dynamics](./asset/appendix_CLOUD_DYNAMICS_ENCODER_FIG_01.png)

![Hypergraph](./asset/appendix_HYPERGRAPH_FIG_01.png)

### Datasets

The loader in `code/four_dataset_code/data.py` supports adapters for:

- **CN-Solar** — gridded solar/meteorological records from the configured archive.
- **NSRDB** — irradiance field and selected-point records from the configured archive.
- **SolarAlabama** — station/field adapter using the configured CERES-derived irradiance proxy; this proxy is not station-measured GHI or plant power.
- **SolarCube** — satellite/NWP and irradiance products prepared through the SolarCube adapter and site list.

The archive layouts, variables, masks, and defaults are documented in `code/four_dataset_code/data.py` and `code/four_dataset_code/prepare_cube.py`. Dataset targets are not interchangeable; check each adapter's metadata before comparing scores. Dataset archives and trained weights are not included in this repository.

Set local paths with environment variables rather than editing source files:

```bash
export HYPERSOLAR_DATA_DIR=/path/to/data
export HYPERSOLAR_CACHE_DIR=/path/to/cache
export HYPERSOLAR_CNSOLAR_ARCHIVE=/path/to/cn_solar.npz
export HYPERSOLAR_NSRDB_ARCHIVE=/path/to/nsrdb.npz
export HYPERSOLAR_SOLARALABAMA_ARCHIVE=/path/to/solar_alabama.npz
export HYPERSOLAR_SOLARCUBE_SITELIST=/path/to/solarcube_sitelist.csv
```

For a full SolarCube run, set `HYPERSOLAR_SOLARCUBE_WARMSTART` to the approved training/validation-only backbone checkpoint required by the adapter. Never use test labels to build preprocessing statistics or warm-start weights.

### Running an experiment

Create a Python environment with PyTorch, CUDA, NumPy, SciPy, pandas, and pvlib installed. From the repository root, configure the data paths above and run a smoke check on one dataset:

```bash
cd code/four_dataset_code
python train.py --dataset CN-Solar --batch 8 
```

Run a single dataset with early stopping:

```bash
python train.py --dataset CN-Solar --batch 8 --epochs 60 --patience 8
```

Run the supported datasets sequentially on one selected GPU:

```bash
python launch.py --gpu 0 --datasets CN-Solar NSRDB SolarAlabama SolarCube --batch 8
```

The launcher performs a smoke run before full training for each dataset and stops if a smoke check or training job fails. Outputs are written under `HYPERSOLAR_CACHE_DIR/results/<dataset>/`; queue logs and state are written under `HYPERSOLAR_CACHE_DIR/queue/`.

### Hyperparameters

The four-dataset V9 Ramp-HG adapter uses the following defaults:

| Setting | Default |
|---|---:|
| Random seed | 42 |
| History / forecast horizon | 72 / 24 hours |
| Hidden width / attention heads | 64 / 4 |
| Maximum epochs / early-stopping patience | 60 / 8 (minimum 5 epochs) |
| Batch size | 8 |
| Optimizer | AdamW, learning rate 1e-4, weight decay 1e-5 |
| Gradient clipping | 1.0 |
| Diffusion steps / ensemble members | 8 / 8 |
| Split | Chronological 70% / 15% / 15% |

Training windows are kept within their chronological split. Normalization is fitted on training data only. For controlled comparisons, keep the dataset version, valid-label mask, target scale, spatial grid, forecast origins, and random seed fixed across models.

### Reproducibility and outputs

Each run should retain its configuration, source revision, training log/history, early-stopping decision, best checkpoint, test truth/prediction archive, metrics, and figures. The current four-dataset trainer optimizes joint field-and-point CSI/GHI losses with a diffusion loss, but its test-evaluation archive and reported metrics currently cover the selected point only; field test metrics/predictions need a matching evaluator before claiming field-level test results. It writes `config.json`, `training_history.json`, `metrics.json`, `test_predictions.npz`, and `DONE.json` in the dataset result directory. Do not compare a run unless its test split and target protocol match the reference.

The 128×128 outputs are computational-grid predictions evaluated against native-grid observations. Randomly initialized encoder adaptations are not pretrained reproductions of the corresponding external methods. Results and pretrained weights are not bundled; cite the exact run configuration and checkpoint when reporting scores.
