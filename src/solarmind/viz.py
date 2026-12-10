"""Shared chart style for notebooks, reports and the dashboard.

Colors come from a validated, colorblind-safe palette: categorical hues are
assigned in a fixed order (never cycled), magnitude uses a single blue ramp,
and status colors are reserved for good/warning/critical states.
"""

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Categorical slots, in order. Color follows the entity, never its rank.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

# Fixed entity -> color mapping, so a plant is the same color on every chart.
PLANT_COLORS = {2105: SERIES[0], 2107: SERIES[1]}

# Reserved status colors (always paired with a label, never color alone).
STATUS = {"good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d"}

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
NEUTRAL = "#9c9c9c"

# Single-hue sequential ramp for magnitude (heatmaps, density).
BLUE_RAMP = LinearSegmentedColormap.from_list(
    "solar_blue",
    ["#f5f9fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
)


def use_style() -> None:
    """Apply the SolarMind matplotlib style: thin marks, recessive axes."""
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.titlesize": 12,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.labelsize": 10,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.prop_cycle": mpl.cycler(color=SERIES),
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "ytick.left": False,
            "lines.linewidth": 2,
            "lines.markersize": 6,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "legend.labelcolor": TEXT_PRIMARY,
            "font.size": 10,
            "image.cmap": "solar_blue",
        }
    )
    if "solar_blue" not in plt.colormaps():
        plt.colormaps.register(BLUE_RAMP)
