# Optimizing Urban Heat Mitigation via AI/ML — Chennai

A physics-informed geospatial machine learning system that identifies urban heat
hotspots, quantifies what drives them, and produces budget-constrained cooling
intervention plans with estimated temperature reductions.

Study area: **Chennai** (80.00–80.40 E, 12.75–13.35 N), 1453 × 2217 grid at 30 m,
EPSG:32644.

---

## What makes this different

Most approaches to this problem fit a regression from vegetation and built-up
indices to land surface temperature, then assert that adding vegetation will
reduce it. That reasoning fails in two specific ways, and both are addressed
here with measurements rather than assurances.

**1. Observational data teaches the wrong lesson about vegetation.** Greenery
co-varies with affluent, low-density neighbourhoods, so an unconstrained model
can learn that trees warm the city and then recommend removing them. Sign
constraints on the network's input gradients make that conclusion unreachable.

**2. Physics cannot predict the temperature, but it can predict the change.**
The surface energy balance requires evaporative fraction, which depends on soil
moisture, irrigation and waste heat — none of it visible from orbit. Measured
here, EF correlates with vegetation cover at only **r = 0.28**. So the roles are
split: ML supplies the absolute level, and physics supplies exact per-pixel
derivatives (`∂Ts/∂albedo`, `∂Ts/∂ε`) that the network's gradients are trained
to match. Every intervention estimate is a *difference* between two model
evaluations, which cancels the fitted part and keeps the physics.

The full reasoning, with the measurements behind each decision, is in
[`outputs/report/decisions.md`](outputs/report/decisions.md).

---

## Key findings

| Finding | Evidence |
|---|---|
| LST derived from the radiative transfer equation, not taken from a product | MAE **0.668 K** vs shipped `ST_B10` over 3.2 M pixels (0.127 K using shipped emissivity, r = 1.000000) |
| Chennai's dry-season heat island **inverts** | Urban 47.54 °C vs rural 47.69 °C on 2024-05-31 → classical SUHI **−0.15 K** |
| The real signal is intra-urban | Intra-urban spread **6.88 K** against a ~1 K urban–rural difference |
| The heat island is **stronger at night** | Sentinel-3: **+1.32 K** at 22:30 local vs **+1.03 K** at 10:00 |
| Hotspots, defined with an effect size and not just a p-value | **523.8 km²**, mean 51.6 °C, **1.30 M people** (11.4%) |
| Built surface dominates the spatial signal | 49.1% of grouped SHAP; vegetation 14.3%, water proximity 9.5% |
| Drivers shift with the sea breeze | Water proximity 11.7% → 7.6% coast to inland; vegetation 12.8% → 15.0% |

---

## Data sources

All retrieved without authentication.

| Dataset | Source | Role |
|---|---|---|
| Landsat 8/9 C2 L2 | Planetary Computer | LST + full radiative transfer chain (`trad`, `urad`, `drad`, `atran`, `emis`) |
| Sentinel-3 SLSTR LST | Planetary Computer | Day/night LST — the nocturnal heat island |
| Sentinel-2 L2A | Planetary Computer | High-resolution vegetation |
| Impact Observatory LULC + ESA WorldCover | Planetary Computer | Land cover, and their disagreement as an uncertainty layer |
| Copernicus DEM GLO-30 | Planetary Computer | Terrain, coastline |
| GHSL BUILT-H / BUILT-S / POP | EC JRC | Building height, built fraction, population |
| ERA5 reanalysis | Open-Meteo archive | Air temperature, humidity, wind, radiation |
| OpenStreetMap | Overpass | *Optional* — roads, water, parks |

Chennai's AOI falls entirely inside Landsat WRS-2 path 142 / row 051, so no
cross-scene mosaicking is needed. Ten near-cloudless hot-season scenes
(2022–2025) form the primary set.

---

## Install

```bash
pip install -r requirements.txt
```

For GPU training, install the CUDA build of PyTorch:

```bash
pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128
```

---

## Run

```bash
python -m uhi.cli acquire      # download every input onto the analysis grid
```

```bash
python -m uhi.cli physics      # RTE retrieval, SUHI, hotspot mapping
```

```bash
python -m uhi.cli features     # build the Parquet feature matrix
```

```bash
python -m uhi.cli train --model both --cv spatial-block
```

```bash
python -m uhi.cli scenario     # simulate all interventions
```

```bash
python -m uhi.cli optimize --budget 500000000
```

```bash
streamlit run app/dashboard.py
```

Every stage caches, so a later failure never means re-downloading imagery.

---

## Layout

```
config/          chennai.yaml · interventions.yaml   — the city is a parameter, not a hardcode
src/uhi/
  acquire/       landsat sentinel3 lulc dem ghsl meteo osm
  physics/       rte emissivity energy_balance suhi
  features/      spectral morphology geography stack
  models/        pinn losses baseline validate
  scenarios/     interventions simulate optimize
app/dashboard.py Streamlit
outputs/report/  decisions.md — the analytical log
tests/           physics tests
```

`src/uhi/models/` imports no geospatial library and reads only Parquet, so it
trains unchanged on Colab or Kaggle. `notebooks/train_colab.ipynb` is the
one-cell handoff.

---

## Validation

```bash
pytest
```

17 physics tests, including a finite-difference check that the analytic energy
balance partials — the quantity the whole approach rests on — match numerical
derivatives to within 2%.

Model validation uses **spatial block cross-validation**. Random splits over
autocorrelated pixels place near-duplicates of test pixels in training; the gap
between the two is reported rather than hidden.

| Strategy | RMSE | R² |
|---|---|---|
| random CV (optimistic) | 1.134 K | 0.9440 |
| **spatial-block CV (honest)** | **1.307 K** | **0.9250** |

---

## Limitations

Stated in full in the dashboard's Limitations view and in the decisions log. The
ones that most affect interpretation:

- Satellite LST is not air temperature and not human heat stress.
- Landsat observes ~10:28 local — never peak heat, never night. Sentinel-3
  covers the diurnal question only at 1 km.
- Evaporative fraction is unobservable; only modelled *responses* are
  physics-constrained, not absolute temperatures.
- Per-pixel modelling omits advection, so water-body cooling is underestimated.
- Costs are order-of-magnitude planning figures and exclude land acquisition.
- A street-scale microclimate model (SOLWEIG, ENVI-met) is the correct next
  step; this system identifies where to point one.
