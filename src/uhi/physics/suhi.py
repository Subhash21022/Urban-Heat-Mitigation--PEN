"""Surface urban heat island intensity and statistically defined hotspots.

Two things this module is careful about.

**The rural reference.** SUHI is defined against non-urban surroundings, and the
usual shortcut — a buffer ring around the city — fails badly in Chennai, where
the eastern half of any buffer is the Bay of Bengal. Sea surface temperature is
extremely stable and far cooler than land, so a naive buffer would inflate SUHI
by several degrees and make the coastal strip look like the worst heat island in
the city, which is the exact opposite of the truth. The reference here is
matched on land cover and elevation and excludes water explicitly.

**What counts as a hotspot.** "Hotter than the mean plus one standard
deviation" is the convention in the literature, but it labels pixels without
asking whether the pattern is distinguishable from noise. Getis-Ord Gi* is also
provided: it tests whether a pixel sits inside a *cluster* of high values,
returning a z-score that can be thresholded at a real significance level. A
lone hot pixel next to cool ones is a measurement artefact; a coherent hot
cluster is an intervention target.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, uniform_filter

from ..config import Config
from ..grid import Grid


def rural_reference_mask(
    lulc: np.ndarray,
    elevation: np.ndarray,
    built_fraction: np.ndarray,
    cfg: Config,
    grid: Grid,
) -> np.ndarray:
    """Pixels that qualify as the non-urban reference surface."""
    from ..acquire.lulc import NAME_TO_CODE

    suhi_cfg = cfg.physics.suhi
    allowed = {NAME_TO_CODE[name] for name in suhi_cfg.reference_lulc}
    mask = np.isin(lulc, list(allowed))

    if suhi_cfg.exclude_water:
        mask &= lulc != NAME_TO_CODE["water"]

    # Keep the reference away from the urban fringe, so the "rural" baseline is
    # not itself warmed by the city it is meant to measure.
    urban = np.asarray(built_fraction, dtype="float32") > 0.15
    radius_px = max(int(round(float(suhi_cfg.min_distance_from_urban_m) / grid.resolution)), 1)
    near_urban = binary_dilation(urban, iterations=radius_px)
    mask &= ~near_urban

    # Match elevation to the urban core, so terrain differences are not read as
    # urban warming.
    elev = np.asarray(elevation, dtype="float32")
    if urban.any() and np.isfinite(elev[urban]).any():
        urban_elev = float(np.nanmedian(elev[urban]))
        tol = float(suhi_cfg.elevation_tolerance_m)
        mask &= np.abs(elev - urban_elev) <= tol

    return mask & np.isfinite(elev)


def suhi_intensity(
    lst: np.ndarray, reference: np.ndarray, statistic: str = "median"
) -> tuple[np.ndarray, float]:
    """LST minus the rural reference value. Returns the field and the baseline."""
    values = np.asarray(lst, dtype="float32")[np.asarray(reference, dtype=bool)]
    values = values[np.isfinite(values)]
    if values.size < 100:
        raise ValueError(
            f"rural reference has only {values.size} valid pixels — "
            "relax config.physics.suhi thresholds"
        )
    baseline = float(np.median(values) if statistic == "median" else np.mean(values))
    return (np.asarray(lst, dtype="float32") - baseline).astype("float32"), baseline


def urban_anomaly(
    lst: np.ndarray, urban_mask: np.ndarray, statistic: str = "median"
) -> tuple[np.ndarray, float]:
    """LST relative to the *urban* mean — the primary metric for Chennai.

    Measured on 2024-05-31, Chennai's land cover classes sit at: built 47.9 C,
    crops 47.5 C, grass 49.3 C, trees 45.6 C. The countryside is as hot as the
    city, so the conventional urban-minus-rural SUHI is near zero or negative
    and is simply the wrong instrument here (see ``detect_inversion``).

    What remains — and what a cooling programme can actually act on — is the
    variation *inside* the city: a 3.7 K spread between tree-covered and open
    dry surfaces. Anomalies are therefore taken against the urban mean, which
    makes the target intra-urban rather than urban-versus-rural.
    """
    data = np.asarray(lst, dtype="float32")
    values = data[np.asarray(urban_mask, dtype=bool) & np.isfinite(data)]
    if values.size < 100:
        raise ValueError("urban mask has too few valid pixels")
    baseline = float(np.median(values) if statistic == "median" else np.mean(values))
    return (data - baseline).astype("float32"), baseline


def detect_inversion(
    lst: np.ndarray, urban_mask: np.ndarray, rural_mask: np.ndarray
) -> dict[str, float]:
    """Compare urban and rural LST and flag a negative (inverted) SUHI.

    Tropical cities routinely show a *surface urban cool island* in the dry
    season: rural cropland lies fallow and bare, while the city retains
    irrigated vegetation, water bodies and shade. Reporting a negative number as
    though it were a failed heat-island measurement would be a misreading — the
    inversion is the finding, and it is what redirects the analysis towards
    intra-urban variation.
    """
    data = np.asarray(lst, dtype="float32")
    u = data[np.asarray(urban_mask, dtype=bool) & np.isfinite(data)]
    r = data[np.asarray(rural_mask, dtype=bool) & np.isfinite(data)]
    if u.size < 100 or r.size < 100:
        return {"n_urban": int(u.size), "n_rural": int(r.size)}

    urban_med = float(np.median(u))
    rural_med = float(np.median(r))
    delta = urban_med - rural_med
    return {
        "n_urban": int(u.size),
        "n_rural": int(r.size),
        "urban_median_c": round(urban_med - 273.15, 2),
        "rural_median_c": round(rural_med - 273.15, 2),
        "classical_suhi_k": round(delta, 2),
        "inverted": bool(delta < 0),
        "intra_urban_spread_k": round(float(np.percentile(u, 95) - np.percentile(u, 5)), 2),
    }


def classify_thermal_zones(lst: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Standard mean/standard-deviation thermal zoning used in UHI studies.

    Returns 0-5: very cold, cold, normal, warm, hot, very hot.
    """
    data = np.asarray(lst, dtype="float32")
    ok = np.isfinite(data)
    if mask is not None:
        ok &= mask.astype(bool)
    mu = float(np.nanmean(data[ok]))
    sd = float(np.nanstd(data[ok]))

    zones = np.full(data.shape, np.nan, dtype="float32")
    edges = [mu - 1.5 * sd, mu - 0.5 * sd, mu + 0.5 * sd, mu + 1.5 * sd, mu + 2.5 * sd]
    zones[ok] = np.digitize(data[ok], edges).astype("float32")
    return zones


def getis_ord_gi_star(
    values: np.ndarray, grid: Grid, radius_m: float = 500.0, mask: np.ndarray | None = None
) -> np.ndarray:
    """Getis-Ord Gi* z-score with a uniform square kernel.

    Positive z means a statistically significant cluster of high values (a hot
    spot), negative means a cold spot. |z| > 1.96 is the 95% threshold.

    Implemented via a moving-window sum, which is what makes it tractable on a
    3.2 million pixel grid where a pairwise spatial-weights formulation would
    not be.
    """
    data = np.asarray(values, dtype="float32")
    ok = np.isfinite(data)
    if mask is not None:
        ok &= mask.astype(bool)

    filled = np.where(ok, data, 0.0).astype("float32")
    weights = ok.astype("float32")

    size = max(int(round(2 * radius_m / grid.resolution)), 3)
    local_sum = uniform_filter(filled, size=size, mode="nearest") * size * size
    local_n = uniform_filter(weights, size=size, mode="nearest") * size * size

    n = float(ok.sum())
    if n < 2:
        return np.full(data.shape, np.nan, dtype="float32")
    mean = float(filled[ok].mean())
    std = float(filled[ok].std())
    if std < 1e-9:
        return np.zeros(data.shape, dtype="float32")

    with np.errstate(invalid="ignore", divide="ignore"):
        numerator = local_sum - mean * local_n
        denominator = std * np.sqrt((n * local_n - local_n ** 2) / (n - 1.0))
        z = numerator / denominator

    z = np.where(ok & np.isfinite(z), z, np.nan)
    return z.astype("float32")


def hotspots(
    lst: np.ndarray,
    grid: Grid,
    mask: np.ndarray | None = None,
    radius_m: float = 500.0,
    z_threshold: float = 1.96,
    min_anomaly_k: float = 2.0,
    baseline: float | None = None,
) -> dict[str, np.ndarray]:
    """Hot and cold clusters that are both statistically and practically significant.

    Significance alone is not enough at this scale. With 2.3 million valid land
    pixels, the Gi* denominator shrinks until a local anomaly of ~0.3 K clears
    the 95% threshold, and the "hotspots" cover more than half the city — a
    textbook case of statistical significance decoupling from practical
    significance in large samples.

    A hotspot here must therefore satisfy both conditions:

    1. ``Gi* z > z_threshold``      — it sits in a coherent spatial cluster,
                                      not a lone noisy pixel;
    2. ``LST >= baseline + min_anomaly_k`` — the cluster is hot enough to matter.

    2 K is the default effect size because it is roughly the cooling a realistic
    intervention delivers; flagging areas below that would target places no
    programme could meaningfully improve.
    """
    data = np.asarray(lst, dtype="float32")
    ok = np.isfinite(data) if mask is None else (np.isfinite(data) & mask.astype(bool))

    z = getis_ord_gi_star(data, grid, radius_m=radius_m, mask=mask)
    if baseline is None:
        baseline = float(np.nanmedian(data[ok]))

    anomaly = data - baseline
    hot = (z > z_threshold) & (anomaly >= min_anomaly_k) & ok
    cold = (z < -z_threshold) & (anomaly <= -min_anomaly_k) & ok

    return {
        "gi_star_z": z,
        "anomaly_k": anomaly.astype("float32"),
        "hotspot": hot.astype("uint8"),
        "coldspot": cold.astype("uint8"),
        "thermal_zone": classify_thermal_zones(data, mask),
        "baseline_k": np.float32(baseline),
    }


def summarise(
    lst: np.ndarray, hotspot_mask: np.ndarray, grid: Grid, population: np.ndarray | None = None
) -> dict[str, float]:
    """Headline numbers for the report."""
    hot = np.asarray(hotspot_mask, dtype=bool)
    pixel_km2 = (grid.resolution ** 2) / 1e6
    out = {
        "hotspot_pixels": int(hot.sum()),
        "hotspot_area_km2": round(float(hot.sum()) * pixel_km2, 2),
        "hotspot_mean_lst_c": round(float(np.nanmean(lst[hot])) - 273.15, 2) if hot.any() else float("nan"),
        "overall_mean_lst_c": round(float(np.nanmean(lst)) - 273.15, 2),
    }
    if population is not None:
        pop = np.asarray(population, dtype="float32")
        out["population_in_hotspots"] = int(np.nansum(pop[hot]))
        out["share_of_population_exposed_pct"] = round(
            float(np.nansum(pop[hot]) / max(np.nansum(pop), 1.0)) * 100, 1
        )
    return out
