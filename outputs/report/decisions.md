# Analytical decisions log

A running record of choices made during the build, each with the evidence that
drove it. Written as the work happens so the final report rests on measurements
rather than recollection.

---

## D1 — Derive LST from the RTE rather than use the shipped product

**Date:** 2026-08-14 · **Scene:** LC08_L2SP_142051_20240531 (Chennai, 2.3% cloud)

Landsat Collection-2 Level-2 ships both a finished surface temperature band
(`ST_B10`) and the atmospheric terms used to produce it. We recompute LST from
the single-channel radiative transfer equation so the physics is auditable and
so emissivity can be varied under intervention scenarios — a static product
cannot respond to a green roof that does not exist yet.

**Validation on 3,206,363 valid pixels:**

| Configuration | MAE | Bias | RMSE | r |
|---|---|---|---|---|
| RTE + shipped emissivity | **0.127 K** | +0.127 K | 0.128 K | 1.000000 |
| RTE + NDVI-derived emissivity | **0.668 K** | −0.407 K | 0.855 K | 0.997803 |

The first row confirms the RTE implementation is exactly correct — r = 1.000000,
and the 0.13 K residual is rounding in the published scale factors. The second
row is the honest end-to-end figure and passes the project's <1.0 K gate.

The gap between the rows is fully explained rather than hand-waved: our
emissivity averages 0.982 against ASTER-GED's 0.974 (bias +0.008), and measured
LST sensitivity is 0.634 K per 0.01 of emissivity. 0.008 × 63 K ≈ 0.5 K, which
accounts for the difference. The physics is internally consistent.

**Incidental confirmation:** atmospheric transmittance over Chennai is 0.399 —
strikingly low against the 0.7–0.9 typical of dry atmospheres, but correct for a
humid tropical coast in May. Had we assumed a mid-latitude transmittance, LST
would have been wrong by several kelvin.

**Derived LST, 2024-05-31, ~10:28 IST:** 28.5 °C (sea) to 72.2 °C, median 46.0 °C,
p99 54.7 °C.

---

## D2 — Vegetation is a continuous variable, not a land-cover class

**Date:** 2026-08-14

The two independent 10 m LULC products disagree far more than expected, and the
disagreement falls squarely on the variable this whole project turns on:

| Class | Impact Observatory 2023 | ESA WorldCover | 
|---|---|---|
| built | 37.9% | 19.2% |
| **trees** | **2.9%** | **17.7%** |
| crops | 19.7% | 21.3% |
| water | 30.1% | 30.5% |

Overall agreement is only 66.8%. Water agrees closely (that is the Bay of
Bengal), so the products are aligned and the disagreement is real classification
conflict, not a registration error.

**Adjudicated with independent NDVI and thermal evidence:**

| Case | pixels | median NDVI | median LST |
|---|---|---|---|
| both say trees | 81,180 | 0.588 | 45.9 °C |
| both say built | 612,410 | 0.284 | 48.2 °C |
| **IO=built, WC=trees** | **281,548** | **0.428** | **48.0 °C** |

The contested pixels sit midway between the two classes in NDVI — but their
temperature is indistinguishable from unambiguous built-up land (48.0 vs
48.2 °C) and clearly warmer than real tree cover (45.9 °C). WorldCover is
over-calling "trees" on Chennai's tree-lined low-rise residential fabric.

**Decision.** No categorical product drives vegetation. Fractional vegetation
cover derived from NDVI is the primary vegetation variable, LULC enters only as
a categorical covariate (Impact Observatory as primary — it is the more
conservative and the more thermally consistent of the two), and the
per-pixel agreement layer is carried forward as an explicit uncertainty feature.

This also matters for scenario realism: a 30 m pixel is never wholly "tree" or
wholly "built", and an intervention that adds 30% canopy to a mixed pixel is
only representable on a continuous scale.

---

## D3 — Chennai's heat island inverts in the dry season; the target is intra-urban

**Date:** 2026-08-14

The conventional metric for this problem is surface urban heat island intensity:
urban LST minus rural LST. Computed on the headline peak-heat scene it comes out
**negative**.

| | 2024-05-31 Landsat |
|---|---|
| urban median (built fraction > 15%) | 47.54 °C |
| rural reference (matched cover + elevation) | 47.69 °C |
| **classical SUHI** | **−0.15 K** |

Land cover on that date explains why:

| class | pixels | LST | NDVI |
|---|---|---|---|
| water | 909,376 | 30.5 °C | 0.050 |
| **trees** | 87,273 | **45.6 °C** | 0.581 |
| wetland | 22,877 | 42.1 °C | 0.453 |
| crops | 602,267 | 47.5 °C | 0.354 |
| built | 1,158,787 | 47.9 °C | 0.320 |
| **grass** | 262,717 | **49.3 °C** | 0.399 |

Grass and crops are as hot as or hotter than built-up land. In pre-monsoon May
the Chennai countryside is dry fallow, while the city retains irrigated
vegetation, tanks and shade. This is a *surface urban cool island* — well
documented for tropical cities in the dry season, and not an error.

**Cross-check with an independent sensor.** Sentinel-3 SLSTR composites over
March–June 2024 (1 km, day ~10:00 and night ~22:30 local):

| | urban (built > 20%) | rural (built < 2%) | SUHI |
|---|---|---|---|
| day | 37.9 °C | 36.9 °C | **+1.03 K** |
| night | 28.2 °C | 26.9 °C | **+1.32 K** |

So the heat island does exist on a seasonal average, and — as classical theory
predicts — it is **stronger at night** (+1.32 K), when built surfaces release the
radiation they stored by day. The single-date May inversion is the dry-season
extreme of a seasonal cycle, not a contradiction of it.

**Decision.** Three consequences:

1. The primary metric is the **intra-urban anomaly** (LST against the *urban*
   median), not urban-minus-rural. The justification is magnitude: the
   intra-urban spread is **6.88 K**, against a ~1 K urban–rural difference. Nearly
   all of the actionable signal is inside the city.
2. Classical SUHI is retained as a reported diagnostic, with the inversion
   stated plainly. A submission that computed urban-minus-rural, obtained a
   negative number and quietly moved on would have drawn the wrong conclusion.
3. Nocturnal heat is treated as a separate outcome. Interventions differ
   sharply here — high albedo does nothing after sunset, while thermal-mass and
   evapotranspiration effects persist — so a daytime-only ranking would
   mis-order them.

---

## D4 — A hotspot needs an effect size, not just a p-value

**Date:** 2026-08-14

Getis-Ord Gi* was chosen over "mean + 1 SD" thresholding because it tests
whether a pixel sits in a coherent *cluster* rather than labelling isolated
pixels. Applied naively it failed, and instructively.

With 2,296,987 valid land pixels, the Gi* variance term shrinks until a local
anomaly of roughly 0.3 K clears the 95% threshold. The result: **1,277 km²
flagged as hotspot — 55% of the land area**, which is not a hotspot map but a
land mask.

This is the standard large-sample decoupling of statistical from practical
significance, and it is a real trap in gridded geospatial work, where n is set
by pixel size rather than by sampling effort.

**Decision.** A hotspot must satisfy both conditions:

1. `Gi* z > 1.96` — a coherent spatial cluster, not a noisy pixel;
2. `LST ≥ urban baseline + 2.0 K` — hot enough to be worth acting on.

The 2 K effect size is set to the order of cooling a realistic intervention
delivers, so the map cannot flag areas no programme could meaningfully improve.

| | before | after |
|---|---|---|
| hotspot area | 1,277.7 km² (55% of land) | **523.8 km² (25.3%)** |
| hotspot mean LST | 49.2 °C | **51.6 °C** |
| population exposed | 5,688,209 (50.1%) | **1,296,113 (11.4%)** |

1.3 million people in 524 km² is a targetable programme. 5.7 million across half
the region is not.

---

## D5 — Physics constrains the *derivatives*, not the level

**Date:** 2026-08-14 · The central modelling decision in the project.

The plan was to constrain the network with a surface-energy-balance residual:
predict LST, require `Rn − G − H − LE ≈ 0`. Building it revealed why that does
not work, and the failure pointed at a better design.

**Step 1 — the naive balance is not merely inaccurate, it is impossible.**
Using radiometric LST directly in the bulk formula `H = ρcp(Ts−Ta)/ra` gave
**H = 707 W/m² against Rn = 516 W/m²** — sensible heat exceeding all available
energy. The cause is standard and well known: a thermal sensor measures the
radiometric temperature of sunlit roofs and roads, not the aerodynamic
temperature of the heat-exchange surface. Over a hot dry city the two differ by
several kelvin.

Adding the excess-resistance term `rex = kB⁻¹/(k·u*)` and calibrating one scalar
fixed the mean: **kB⁻¹ = 4.19** (against ~2 for closed vegetation — higher for
urban, as expected), giving Rn 516, G 118, H 318, LE 80 W/m², Bowen ratio 4.0.

**Step 2 — but per-pixel closure still failed.** Residual MAE stayed at
299 W/m², and inverting the balance to *predict* LST from surface properties
gave **RMSE 9.6 K, r = 0.15**, with both fitted parameters pinned at their
bounds.

**Step 3 — the solver was not at fault.** A synthetic round-trip recovers a
known temperature to **0.00000 K**, and its sensitivities are physically clean:
albedo 0.18→0.60 gives −6.12 K, EF 0.54→0.60 gives −1.26 K.

**Step 4 — the real obstacle is that evaporative fraction is unobservable.**
EF depends on soil moisture, irrigation, water table and anthropogenic heat.
Inferred per pixel from the closed budget, it correlates with fractional
vegetation cover at only **r = +0.28**. No satellite-derived vegetation index
can supply it.

**Decision.** Physics cannot predict the absolute temperature, but it predicts
the *response to a change* exactly — and every cooling scenario is a question
about response, not level. So the roles are split:

* **ML supplies the level**, absorbing the unobserved local moisture and
  anthropogenic terms that make absolute prediction impossible;
* **Physics supplies the derivatives.** EF is inferred per pixel so the budget
  closes exactly there, and the implicit function theorem then gives exact local
  partials `∂Ts/∂albedo`, `∂Ts/∂EF`, `∂Ts/∂ε`.

The training loss therefore matches the network's *input gradients* to the
physics-derived partials, instead of matching a predicted temperature to a
physically un-predictable one.

Measured `∂Ts/∂albedo` by land cover (K per unit albedo):

| trees | grass | crops | **built** | bare | wetland |
|---|---|---|---|---|---|
| −11.69 | −16.43 | −13.03 | **−10.61** | −14.36 | −6.86 |

A cool roof on a median built pixel (Δalbedo = 0.42) linearises to **−4.46 K**;
applying the 70% realistic roof coverage brings it to ≈ −3.1 K, and the
nonlinear `Ts⁴` term reduces it further — landing inside the 1–3 K the
literature reports for neighbourhood-scale cool roofs.

This is a stronger guarantee than the original plan. Constraining derivatives
directly enforces the property that scenario estimates actually depend on, and
it is why the counterfactuals can be defended rather than merely reported.

---

## D6 — Cool pavement cools the ground and heats the pedestrian

**Date:** 2026-08-15

The brief asks about heat *stress*, which is not surface temperature. A person
on a street exchanges radiation with the sky through the visible sky fraction
and with surrounding surfaces through the rest, while absorbing direct and
reflected shortwave. That is mean radiant temperature, and both of its inputs —
LST at 30 m and sky view factor from morphology — were already in the pipeline.

Conditions on 2024-05-31 at ~10:28 IST, land pixels:

| quantity | median |
|---|---|
| air temperature (ERA5) | 36.2 °C |
| land surface temperature | 47.6 °C |
| **mean radiant temperature** | **48.9 °C** |
| heat index (feels-like) | 43.8 °C |
| UTCI (approx.) | 35.1 °C |

**95.7% of land area sits in the "strong heat stress" UTCI band before
11 a.m.**, with a further 3.9% in "very strong".

**The finding.** Raising pavement albedo from 0.10 to 0.35 across built land
(n = 421,859 pixels):

| | effect |
|---|---|
| land surface temperature | **−1.19 K** |
| pedestrian mean radiant temperature | **+1.92 K** |

Cool pavement genuinely cools the ground and genuinely heats the person standing
on it, because the pedestrian is inside the reflected beam. An analysis
reporting only LST would rank it a clear win and recommend it for exactly the
busy streets where it does most harm.

**Decision.** Cool pavement is retained in the catalogue but carries a mandatory
pedestrian-comfort caveat and is never recommended for high-footfall streets on
LST grounds alone. This is why the intervention catalogue records contested
evidence rather than a single expected value.

**Scope limit, stated plainly.** This MRT model captures reflected shortwave and
view-factor longwave. It does *not* model shading of the direct solar beam,
which is the dominant pedestrian benefit of tree canopy. MRT results are
therefore trustworthy for albedo interventions at ground level and
systematically **understate** street trees; the canopy figure is not reported.
Cool roofs are excluded from this comparison for a simpler reason — pedestrians
do not stand on roofs, so roof albedo barely enters a street-level view factor.
