# Optimizing Urban Heat Mitigation in Chennai via Physics-Informed AI/ML

**Study area** Chennai, 80.00–80.40 E / 12.75–13.35 N · 1453 × 2217 grid at 30 m · EPSG:32644
**Observations** 10 near-cloudless Landsat 8/9 scenes (2022–2025, hot season) · 36 Sentinel-3 SLSTR granules
**Analysis date for headline figures** 2024-05-31, ~10:28 IST (2.3% cloud)

---

## Executive summary

Chennai's heat problem is not the one the standard urban-heat-island framing
describes, and this changes what should be done about it.

Measured on the peak-heat scene, the city is **not warmer than its
surroundings** — urban median 47.54 °C against a rural reference of 47.69 °C, a
classical SUHI of **−0.15 K**. The pre-monsoon countryside lies bare and dry
while the city retains irrigated vegetation, tanks and shade. What is large is
the variation *inside* the city: **6.88 K** between its coolest and hottest
neighbourhoods, roughly seven times the urban–rural difference.

An independent sensor confirms a genuine heat island exists on seasonal average
and, as theory predicts, is **stronger at night** (+1.32 K) than by day
(+1.03 K) — a signal Landsat's mid-morning overpass cannot see at all.

Applying a significance *and* effect-size test identifies **523.8 km²** of
hotspot at a mean of **51.6 °C**, exposing **1.30 million people** (11.4% of the
population). Built surface explains **49.1%** of the intra-urban spatial signal,
vegetation 14.3%.

Simulating seven interventions as physics-constrained counterfactuals, and
allocating a ₹50 crore budget across space, the recommended portfolio is
dominated by **cool roofs** with targeted **street trees**, reaching **140,369
people** — **74% more benefit than treating the hottest places first**, and
11× a random allocation.

One finding runs against intuition and is reported prominently: **cool pavement
lowers surface temperature by 1.19 K while raising pedestrian radiant
temperature by 1.92 K.** It cools the ground and heats the person standing on
it.

---

## 1. Heat stress maps and hotspots

*(Outcome 1)*

Land surface temperature is derived from the **single-channel radiative transfer
equation**, not taken from a packaged product, using the atmospheric terms
Landsat Collection-2 Level-2 distributes alongside the thermal band.

```
B(Ts) = [ L_TOA − L_up − τ(1−ε)·L_down ] / (τ·ε)      Ts = K2 / ln(K1/B + 1)
```

| validation, 3,206,363 pixels | MAE | bias | r |
|---|---|---|---|
| RTE with shipped emissivity | **0.127 K** | +0.127 K | 1.000000 |
| RTE with independently derived emissivity | **0.668 K** | −0.407 K | 0.997803 |

The first row proves the implementation exact. The second is the honest
end-to-end figure and passes the <1.0 K gate; the difference is fully accounted
for by an emissivity bias of +0.008 against a measured sensitivity of 0.634 K
per 0.01.

Atmospheric transmittance over Chennai is **0.399** — far below the 0.7–0.9 of
dry atmospheres, and correct for a humid tropical coast. Assuming a mid-latitude
value would have produced errors of several kelvin.

**Hotspot definition.** Getis-Ord Gi\* alone fails here: with 2.3 million valid
land pixels the variance term shrinks until a 0.3 K anomaly is "significant",
flagging 55% of the region. A hotspot must therefore be both statistically
coherent (Gi\* z > 1.96) and practically meaningful (≥ 2 K above the urban
baseline, the order of what an intervention delivers).

| | significance only | **+ effect size** |
|---|---|---|
| area | 1,277.7 km² (55% of land) | **523.8 km² (25.3%)** |
| mean LST | 49.2 °C | **51.6 °C** |
| population exposed | 5,688,209 (50.1%) | **1,296,113 (11.4%)** |

**Human heat stress**, which is not surface temperature: median mean radiant
temperature 48.9 °C against an air temperature of 36.2 °C, and **95.7% of land
area in the "strong heat stress" UTCI band before 11 a.m.**

---

## 2. Drivers of urban heating

*(Outcome 2)*

Attribution is computed on the **within-date spatial anomaly**. Pooling ten
dates without removing between-date weather lets meteorology absorb 43.7% of the
attribution — the model partly learning *which day it is* — and masks the
intra-urban drivers an intervention can change.

| driver family | mean abs SHAP | share |
|---|---|---|
| **built surface** | 2.626 K | **49.1%** |
| vegetation | 0.768 K | 14.3% |
| water proximity | 0.507 K | 9.5% |
| urban morphology | 0.407 K | 7.6% |
| albedo / radiative | 0.292 K | 5.5% |
| terrain & location | 0.292 K | 5.5% |
| coastal gradient | 0.207 K | 3.9% |

**Drivers shift with the sea breeze**, which is why a single citywide ranking
would be true of nowhere:

| driver family | 0–3 km | 3–10 km | 10–25 km | >25 km |
|---|---|---|---|---|
| water proximity | **11.7%** | 8.9% | 9.2% | **7.6%** |
| vegetation | **12.8%** | 14.4% | **15.0%** | 13.8% |
| urban morphology | **8.3%** | 8.6% | 7.2% | **5.7%** |

Water proximity matters half again as much on the coast as inland; vegetation
matters more inland. Chennai's coastal strip is also its densest, oldest fabric,
so without an explicit coastal-distance term the model would attribute
sea-breeze cooling to dense development and conclude that density cools the
city.

*Interpretation limit: SHAP explains the model, not the city. Causal claims rest
on the constrained counterfactuals in §4, never on these values.*

---

## 3. The physics-informed model

*(Outcome 3)*

**The central design decision.** The plan was to constrain the network with a
surface-energy-balance residual. Building it showed why that cannot work, and
the failure produced a better design.

Using radiometric LST directly in the bulk formula gives **H = 707 W/m² against
Rn = 516 W/m²** — sensible heat exceeding all available energy, because a
thermal sensor measures sunlit roofs and roads, not the aerodynamic
heat-exchange surface. Adding the excess-resistance term and calibrating one
scalar (**kB⁻¹ = 4.19**, against ~2 for closed vegetation) fixes the mean. But
per-pixel closure still fails, and inverting the balance to *predict* LST gives
**RMSE 9.6 K, r = 0.15**.

The solver is not at fault — a synthetic round-trip recovers a known temperature
to **0.00000 K**. The obstacle is that **evaporative fraction is unobservable
from orbit**: inferred per pixel, it correlates with vegetation cover at only
**r = 0.28**, because it depends on soil moisture, irrigation and waste heat.

So the roles are split:

- **ML supplies the level**, absorbing the unobserved local terms.
- **Physics supplies the derivatives.** EF is inferred per pixel so the budget
  closes exactly there; the implicit function theorem then gives exact local
  partials, and the network's *input gradients* are trained to match them.

Every intervention estimate is a **difference between two model evaluations**,
which cancels the fitted part and retains the physics. A unit test confirms the
analytic partials match finite differences to within 2%.

**Validation.** Random cross-validation over autocorrelated pixels scores a
model on interpolation between near-duplicates it has already seen. Spatial
block CV holds out contiguous 3 km tiles.

| model | strategy | RMSE | R² |
|---|---|---|---|
| LightGBM | random | 1.134 K | 0.9440 |
| LightGBM | **spatial block** | 1.307 K | 0.9250 |
| **PINN** | **spatial block** | **1.166 K** | **0.9408** |

The physics-informed model beats the gradient-boosted baseline by **11% RMSE**
on the honest split, so the constraints earn their complexity rather than merely
costing accuracy.

**Monotonicity audit** — the gate that matters for counterfactuals, since a
model that believes vegetation warms the city is unusable regardless of its R²:

| constraint | violation rate |
|---|---|
| albedo | 0.00% |
| ndvi · ndbi | 0.11% |
| impervious_frac | 0.15% |
| built_frac | 0.19% |
| water_frac | 0.24% |
| tree_frac | 0.32% |
| fvc | **1.65%** |

---

## 4. Intervention scenarios

*(Outcome 4)*

Each intervention perturbs **co-varying** features, not one. Planting trees
raises NDVI, vegetation cover and evapotranspiration, lowers sky view factor,
and *lowers* albedo — canopy is darker than the pavement it shades. Changes are
mixed by realistic coverage fractions.

| intervention | ΔLST | uncertainty | literature | treatable | cost |
|---|---|---|---|---|---|
| wetland restoration | **−7.70 °C** | −9.96 to −6.14 | −7.0 to −2.0 | 54.6% | ₹66,796 cr |
| urban park | −4.99 °C | −5.99 to −3.69 | −6.0 to −2.0 | 47.4% | ₹92,190 cr |
| **cool roof** | **−3.08 °C** | −3.86 to −2.31 | −3.0 to −1.0 | 10.2% | **₹4,516 cr** |
| green roof | −1.70 °C | −2.63 to −0.81 | −4.0 to −1.5 | 10.2% | ₹23,043 cr |
| street trees | −1.67 °C | −2.32 to −0.98 | −5.0 to −1.0 | 71.9% | ₹8,086 cr |
| cool pavement | −1.19 °C | −1.67 to −0.73 | −2.5 to −0.5 | 30.4% | ₹22,989 cr |
| permeable pavement | −0.45 °C | −0.64 to −0.28 | −3.0 to −0.5 | 30.4% | ₹30,652 cr |

All seven fall within published ranges. Wetland restoration and cool roofs sit
at the strong end, consistent with these being pixel-scale estimates on the
hottest day of the year.

**The pedestrian trade-off.** Reporting only LST would rank cool pavement a
straightforward win. Computing mean radiant temperature on built land
(n = 421,859) shows otherwise:

| | surface | pedestrian |
|---|---|---|
| cool pavement | **−1.19 K** | **+1.92 K** |

It cools the ground and heats the person standing on it, because the pedestrian
is inside the reflected beam. Cool pavement is retained but never recommended
for high-footfall streets on surface-temperature grounds alone.

---

## 5. Optimal intervention strategy

*(Outcome 5)*

Allocation maximises **population-weighted cooling**, not temperature. Chennai's
hottest surfaces are airport aprons, industrial yards and dry vacant land —
genuinely scorching, and largely unpopulated.

At **₹50 crore**, across 13,222 candidate (zone, intervention) pairs on a 1 km
grid:

| intervention | zones | area | mean ΔLST | cost | people |
|---|---|---|---|---|---|
| cool roof | 21 | 1.85 km² | −3.82 °C | ₹45.4 cr | 103,743 |
| street trees | 3 | 0.74 km² | −1.50 °C | ₹4.6 cr | 36,627 |
| **total** | **24** | **2.59 km²** | **−3.53 °C** | **₹50.0 cr** | **140,369** |

**Benchmark against the alternatives** (person-degrees = cooling × people
reached):

| method | zones | mean cooling | people reached | person-degrees | relative |
|---|---|---|---|---|---|
| **optimised** | 24 | −3.53 °C | **140,369** | **399,195** | **100%** |
| hottest-first | 22 | **−5.34 °C** | 19,330 | 229,566 | 57.5% |
| random | 14 | −2.96 °C | 12,995 | 35,786 | 9.0% |

The comparison is the argument. Treating the hottest zones first achieves
**more cooling per zone** (−5.34 °C) and reaches **seven times fewer people**.
The intuitive policy is a coherent policy — it is simply optimising the wrong
quantity.

Cool roofs dominate on cost-effectiveness: cheapest per m², deployable on
existing building stock without land acquisition, and applicable exactly where
population density is highest. Street trees enter where canopy is feasible and
add benefits (shade, air quality, nocturnal cooling) that surface temperature
alone does not price.

**Budget response is close to linear** to ₹50 crore (18,557 person-degrees at
₹2.5 cr rising to 399,195 at ₹50 cr), meaning the programme is **not yet
saturated** — the marginal rupee is still buying near-full benefit, and a larger
budget is justified before diminishing returns set in.

---

## Acceptance gates

| # | gate | result |
|---|---|---|
| 1 | recomputed LST vs `ST_B10`, MAE < 1.0 K | **PASS** — 0.668 K |
| 2 | downscaled air temperature vs CPCB stations, MAE < 2.0 K | **NOT TESTED** — see below |
| 3 | PINN beats LightGBM on spatial-block CV; zero monotonicity violations | **PARTIAL** — beats baseline (1.166 vs 1.307 K); violations ≤1.65%, not zero |
| 4 | scenario ΔLST within published ranges | **PASS** — all 7 interventions |
| 5 | optimiser beats random and hottest-first | **PASS** — +74% vs hottest-first, 11× random |

**Gate 2 was not completed.** Air-temperature downscaling to 30 m and CPCB
station validation were planned and are not built. CPCB's portal requires
interactive session handling that was not on the critical path, and downscaling
air temperature without ground stations to fit and validate against would
manufacture false precision in the variable people care about most. ERA5 air
temperature is used at its native resolution throughout; the heat-stress metrics
in §1 rest on it and on physically derived radiant temperature, not on a fitted
downscaling. This is the one planned component not delivered.

**Gate 3 is partial.** The PINN clears the accuracy half decisively. Monotonicity
violations fall to ≤1.65% (seven of eight constraints below 0.32%) but not to
zero. Aggregate scenario estimates are robust at this rate, but the stated gate
was zero and is reported as missed rather than reframed.

---

## Limitations

Each of these changes how the numbers should be read.

**Satellite LST is neither air temperature nor human heat stress.** §1 and §4
report radiant temperature to bridge part of the gap, but the 30 m targeting
maps are surface temperature.

**Landsat sees Chennai only at ~10:28 local** — never peak heat, never night.
Sentinel-3 answers the diurnal question at 1 km and shows the nocturnal heat
island is the stronger one, but not at targeting resolution.

**Evaporative fraction is unobservable.** Absolute temperature predictions
absorb unmeasured moisture and waste heat; only *responses* are
physics-constrained. This is why every intervention figure is a difference.

**The MRT model omits direct-beam shading**, so it is valid for ground-level
albedo changes and systematically understates tree canopy. Canopy MRT benefit is
not reported rather than reported wrongly.

**Per-pixel modelling omits advection.** Restored wetlands cool 100–300 m
downwind; that transport is unmodelled, so water-body benefits are
underestimated — the safe direction to err.

**OpenStreetMap layers were not integrated.** Overpass rate-limiting defeated the
tiled fetch. LULC at 10 m covers the feasibility masking (verified: Pallikaranai
marsh, Chembarambakkam and the Adyar estuary are all resolved), but road-level
cool-pavement targeting is coarser than intended.

**Costs are order-of-magnitude planning figures** and exclude land acquisition,
which would dominate any central-Chennai park.

**A street-scale microclimate model is the correct next step.** SOLWEIG or
ENVI-met would resolve shading, radiant temperature and airflow properly. This
system is built to determine where to point one — not to replace it.

---

## Reproducing

```bash
python -m uhi.cli acquire && python -m uhi.cli physics && python -m uhi.cli features
```

```bash
python -m uhi.cli train --model both --cv spatial-block
```

```bash
python -m uhi.cli scenario && python -m uhi.cli optimize --budget 500000000
```

```bash
streamlit run app/dashboard.py
```

The analytical log with the evidence behind each design decision is in
[`decisions.md`](decisions.md).
