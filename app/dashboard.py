"""Streamlit dashboard for the Chennai urban heat mitigation system.

Run with::

    streamlit run app/dashboard.py

Five views, following the objectives of the brief: where the heat is, what
drives it, what an intervention would do, where to spend a budget, and what the
analysis cannot tell you. The last one is not filler — a decision-support tool
that hides its own limits is worse than no tool, because it invites confident
action on estimates that do not support it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uhi.config import load_config          # noqa: E402
from uhi.grid import Grid                   # noqa: E402

st.set_page_config(page_title="Chennai Urban Heat", page_icon="🌡️", layout="wide")

PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
RAW = ROOT / "data" / "raw"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
@st.cache_resource
def get_config():
    cfg = load_config()
    return cfg, Grid.from_config(cfg)


@st.cache_data
def load_raster(path: str) -> np.ndarray | None:
    import rasterio

    full = Path(path)
    if not full.exists():
        return None
    with rasterio.open(full) as src:
        return src.read(1)


@st.cache_data
def load_csv(path: str) -> pd.DataFrame | None:
    full = Path(path)
    return pd.read_csv(full) if full.exists() else None


@st.cache_data
def load_features(max_rows: int = 250_000) -> pd.DataFrame | None:
    path = PROCESSED / "features_primary.parquet"
    if not path.exists():
        return None
    frame = pd.read_parquet(path)
    headline = frame[frame["date"] == frame["date"].max()]
    if len(headline) > max_rows:
        headline = headline.sample(max_rows, random_state=42)
    return headline.reset_index(drop=True)


@st.cache_resource
def load_model():
    from uhi.models import pinn

    path = OUTPUTS / "models" / "pinn.pt"
    if not path.exists():
        return None, None
    return pinn.load(path)


def downsample(array: np.ndarray, factor: int = 4) -> np.ndarray:
    """Block-average for display. Full 3.2 M pixel arrays stall the browser."""
    h = (array.shape[0] // factor) * factor
    w = (array.shape[1] // factor) * factor
    trimmed = array[:h, :w].astype("float32")
    return np.nanmean(trimmed.reshape(h // factor, factor, w // factor, factor), axis=(1, 3))


def heat_figure(array: np.ndarray, title: str, label: str, cmap: str = "inferno",
                vmin=None, vmax=None):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 8))
    image = ax.imshow(array, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title, fontsize=11)
    ax.axis("off")
    fig.colorbar(image, ax=ax, shrink=0.7, label=label)
    fig.tight_layout()
    return fig


cfg, grid = get_config()

st.title("🌡️ Chennai Urban Heat Mitigation")
st.caption(
    "Physics-informed geospatial ML · Landsat 8/9 C2L2 + Sentinel-3 + GHSL + ERA5 · "
    f"{grid.width}×{grid.height} grid at {grid.resolution:.0f} m, EPSG:32644"
)

view = st.sidebar.radio(
    "View",
    ["Heat hotspots", "Heat drivers", "Intervention explorer",
     "Budget optimiser", "Limitations"],
)
st.sidebar.markdown("---")
st.sidebar.caption(
    f"Study area {cfg.city.name}\n\nHeadline scene {cfg.landsat.headline_scene} "
    f"(~10:28 IST)\n\nHot season pooled {cfg.landsat.hot_season_months}"
)


# ---------------------------------------------------------------------------
if view == "Heat hotspots":
    st.header("Where the heat is")

    scene = cfg.landsat.headline_scene
    lst = load_raster(str(PROCESSED / f"lst_{scene}.tif"))
    hotspot = load_raster(str(PROCESSED / f"hotspot_{scene}.tif"))

    if lst is None:
        st.warning("Run `python -m uhi.cli physics` to generate the heat rasters.")
    else:
        lst_c = downsample(lst) - 273.15
        col1, col2 = st.columns(2)
        with col1:
            st.pyplot(heat_figure(
                lst_c, f"Land surface temperature · {scene}", "°C",
                vmin=float(np.nanpercentile(lst_c, 1)),
                vmax=float(np.nanpercentile(lst_c, 99)),
            ))
        with col2:
            if hotspot is not None:
                mask = downsample(hotspot.astype("float32"))
                st.pyplot(heat_figure(
                    mask, "Hotspots (Gi* significant and ≥2 K above urban baseline)",
                    "hotspot fraction", cmap="Reds",
                ))

        population = load_raster(str(RAW / "ghsl" / "population.tif"))
        if hotspot is not None and population is not None:
            hot = hotspot.astype(bool)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Hotspot area", f"{hot.sum() * 900 / 1e6:,.0f} km²")
            c2.metric("Mean hotspot LST", f"{np.nanmean(lst[hot]) - 273.15:,.1f} °C")
            c3.metric("People in hotspots", f"{np.nansum(population[hot]) / 1e6:,.2f} M")
            c4.metric("Share of population", f"{np.nansum(population[hot]) / np.nansum(population) * 100:,.1f} %")

    st.markdown("---")
    st.subheader("Day versus night — the heat island is stronger after dark")
    day = load_raster(str(RAW / "sentinel3" / "lst_day.tif"))
    night = load_raster(str(RAW / "sentinel3" / "lst_night.tif"))
    if day is not None and night is not None:
        c1, c2 = st.columns(2)
        with c1:
            st.pyplot(heat_figure(downsample(day) - 273.15,
                                  "Sentinel-3 day (~10:00 local)", "°C"))
        with c2:
            st.pyplot(heat_figure(downsample(night) - 273.15,
                                  "Sentinel-3 night (~22:30 local)", "°C", cmap="magma"))
        st.info(
            "Landsat only ever sees ~10:28 local time. Sentinel-3 shows the "
            "classic nocturnal heat island — urban minus rural is **+1.32 K at "
            "night** against **+1.03 K by day** — which is why interventions are "
            "ranked on both. High albedo stops working at sunset; thermal mass "
            "and evapotranspiration do not."
        )


# ---------------------------------------------------------------------------
elif view == "Heat drivers":
    st.header("What drives the heat")

    drivers = load_csv(str(OUTPUTS / "models" / "driver_attribution.csv"))
    if drivers is None:
        st.warning("Run `python -m uhi.cli train --model baseline` to compute attribution.")
    else:
        st.caption(
            "Grouped SHAP on the **within-date spatial anomaly**. Pooling dates "
            "without removing between-date weather would let meteorology absorb "
            "44% of the attribution and mask the intra-urban drivers that "
            "interventions can actually change."
        )
        col1, col2 = st.columns([2, 3])
        with col1:
            st.dataframe(drivers, hide_index=True, use_container_width=True)
        with col2:
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(7, 4))
            ax.barh(drivers["driver_family"], drivers["share_pct"], color="#c1440e")
            ax.invert_yaxis()
            ax.set_xlabel("share of explained spatial variation (%)")
            ax.grid(axis="x", alpha=0.3)
            fig.tight_layout()
            st.pyplot(fig)

    coastal = load_csv(str(OUTPUTS / "models" / "driver_attribution_by_coast.csv"))
    if coastal is not None:
        st.subheader("Drivers shift with distance from the coast")
        pivot = coastal.pivot(index="driver_family", columns="distance_to_coast",
                              values="share_pct")
        order = [c for c in ["0-3km", "3-10km", "10-25km", ">25km"] if c in pivot.columns]
        st.dataframe(pivot[order], use_container_width=True)
        st.info(
            "Water proximity carries **11.7%** of the signal within 3 km of the "
            "shore but only **7.6%** beyond 25 km, while vegetation rises from "
            "12.8% to 15.0%. A single citywide ranking of drivers would be true "
            "of nowhere in particular — which is why the sea breeze is modelled "
            "explicitly rather than left to confound the attribution."
        )


# ---------------------------------------------------------------------------
elif view == "Intervention explorer":
    st.header("What would an intervention do?")

    results = load_csv(str(OUTPUTS / "scenario_results.csv"))
    if results is None:
        st.warning("Run `python -m uhi.cli scenario` to simulate interventions.")
    else:
        st.dataframe(results, hide_index=True, use_container_width=True)
        st.caption(
            "Every figure is a **difference between two model evaluations** — the "
            "observed surface, and the same surface with the intervention applied. "
            "Differencing cancels the fitted level and keeps the physics-constrained "
            "response. `verdict = REVIEW` flags an estimate outside published ranges, "
            "which is treated as a defect to investigate rather than a finding."
        )

    features = load_features()
    model, scaler = load_model()
    if features is not None and model is not None:
        st.markdown("---")
        st.subheader("Try one")
        from uhi.scenarios import simulate as sim

        names = list(cfg.get("interventions", {}).keys())
        choice = st.selectbox("Intervention", names, index=names.index("cool_roof") if "cool_roof" in names else 0)
        spec = cfg.interventions[choice]
        st.caption(spec.get("description", ""))

        if st.button("Simulate", type="primary"):
            with st.spinner("Running counterfactual…"):
                out = sim.simulate(features, choice, model, scaler, cfg)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Mean cooling", f"{out['mean_delta_lst_c']:+.2f} °C")
            c2.metric("Treatable pixels", f"{out['share_treatable_pct']:.1f} %")
            c3.metric("Area", f"{out['treated_area_km2']:,.0f} km²")
            c4.metric("Cost", f"₹{out['cost_inr_crore']:,.0f} cr")
            low, high = out["uncertainty_range_c"]
            st.write(f"**Uncertainty range:** {low:+.2f} to {high:+.2f} °C · "
                     f"**literature:** {out['literature_range_c'][0]} to {out['literature_range_c'][1]} °C")
            if spec.get("notes"):
                st.warning(spec["notes"])


# ---------------------------------------------------------------------------
elif view == "Budget optimiser":
    st.header("Where to spend the money")

    allocation = load_csv(str(OUTPUTS / "optimal_allocation.csv"))
    comparison = load_csv(str(OUTPUTS / "pareto_front.csv"))

    if allocation is None:
        st.warning("Run `python -m uhi.cli optimize` to generate an allocation.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Zones treated", f"{len(allocation):,}")
        c2.metric("Total cost", f"₹{allocation['cost_inr'].sum() / 1e7:,.0f} cr")
        c3.metric("People reached", f"{allocation['population'].sum() / 1e6:,.2f} M")

        st.subheader("Allocation by intervention")
        by_type = allocation.groupby("intervention").agg(
            zones=("zone", "count"),
            area_km2=("area_km2", "sum"),
            mean_cooling_c=("mean_delta_lst_c", "mean"),
            cost_crore=("cost_inr", lambda s: s.sum() / 1e7),
            population=("population", "sum"),
        ).reset_index().sort_values("cost_crore", ascending=False)
        st.dataframe(by_type, hide_index=True, use_container_width=True)

        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 6))
        scatter = ax.scatter(allocation["x"], allocation["y"],
                             c=-allocation["mean_delta_lst_c"], s=6, cmap="viridis")
        ax.set_aspect("equal")
        ax.set_title("Selected zones, coloured by cooling delivered")
        ax.set_xlabel("easting (m)")
        ax.set_ylabel("northing (m)")
        fig.colorbar(scatter, ax=ax, shrink=0.7, label="cooling (K)")
        fig.tight_layout()
        st.pyplot(fig)

    if comparison is not None:
        st.subheader("Cooling versus budget")
        st.line_chart(comparison.set_index("budget_crore")["person_degrees"])
        st.caption(
            "Person-degrees — cooling weighted by the people who receive it. "
            "Optimising raw temperature instead would send the budget to airport "
            "aprons and industrial yards, which are genuinely the hottest surfaces "
            "in Chennai and where nobody lives."
        )


# ---------------------------------------------------------------------------
else:
    st.header("What this analysis cannot tell you")
    st.markdown(
        """
These limits are not disclaimers bolted on at the end; each one changes how the
numbers above should be read.

**Satellite LST is not air temperature, and neither is human heat stress.**
The model predicts the radiometric temperature of surfaces. A person standing on
a cooled pavement experiences air temperature, humidity, wind and radiation from
every surface around them. Cool pavement in particular can lower surface
temperature while *raising* the radiant load on a pedestrian.

**Landsat sees Chennai at ~10:28 local time — never at peak heat, never at
night.** Sentinel-3 partially fills this in at 1 km and shows the nocturnal
heat island is the stronger one (+1.32 K against +1.03 K by day), but the 30 m
targeting maps are daytime-only.

**Chennai's dry-season heat island inverts.** On 2024-05-31 the countryside was
*hotter* than the city (−0.15 K), because pre-monsoon cropland lies bare while
the city holds irrigated vegetation and tanks. Intra-urban variation is 6.88 K
against a ~1 K urban–rural difference, which is why every target here is
intra-urban.

**Evaporative fraction is unobservable from space.** It correlates with
vegetation cover at only r = 0.28. The model's *absolute* temperature therefore
absorbs unmeasured soil moisture, irrigation and waste heat; only its
*response to change* is physics-constrained. This is why every intervention
figure is reported as a difference, never as an absolute prediction.

**Association is not causation.** SHAP explains the model, not the city. The
counterfactuals are defensible because the network's albedo and emissivity
gradients are trained against exact energy-balance partials and its
monotonicity is enforced — not because correlation was reinterpreted as effect.

**Per-pixel modelling misses advection.** A restored wetland cools its
surroundings for 100–300 m downwind. That transport is not represented, so
water-body benefits are underestimated — the safe direction to err.

**Costs are planning-grade.** Order-of-magnitude Indian market rates. Land
acquisition, which would dominate any central-Chennai park, is excluded
entirely.

**A microclimate model is the right next step.** SOLWEIG or ENVI-met would
resolve shading, mean radiant temperature and airflow at street scale. This
system is built to identify *where* and *what* to study at that level, not to
replace it.
        """
    )
