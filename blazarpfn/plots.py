"""
plots.py -- The paper's figures, one panel per function.

Each function draws on ax (created if missing) and returns it; none shows or writes a file.
The latent-space functions take cat: the catalogue completed with the embeddings table
(embeddings.with_embeddings), in the frame of the published table where the zones (ELLIPSES) are defined.
"""
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse

from .analysis import category, intervals, population_mask
from .config import BCU_BLL_THRESHOLD, BCU_MAX_UNCERTAINTY, EMBEDDING_COLUMNS, ELLIPSES, P_BLL_BINS, POPULATIONS

FS = 20                                                           # text size
POP_COLORS = dict(zip(POPULATIONS, ["red", "forestgreen", "royalblue"]))
POP_SHORT = dict(zip(POPULATIONS, ["FSRQ", "CLB", "BL Lac"]))
CATEGORY_STYLE = {                                                # figure 3
    "FSRQ": ("red", "FSRQ"),
    "BCU_FSRQ": ("orange", r"FSRQ-like BCU ($P_{BLL} < 0.2$)"),
    "BCU": ("forestgreen", r"BCU ($0.2 \leq P_{BLL} \leq 0.9$)"),
    "BCU_BLL": ("cyan", r"BL Lac-like BCU ($P_{BLL} > 0.9$)"),
    "BLL": ("royalblue", "BL Lac"),
}
SED_COLORS = {"LSP": "orange", "ISP": "turquoise", "HSP": "blueviolet", "UNK": "white"}
Z_LOG_BINS = [-2, -0.3, 0, 0.2, 0.35, 0.5, 0.7]                   # log10(z), figure 4
Z_COLORS = ["yellow", "orange", "red", "green", "blue", "violet"]
KDE_BAND = dict(zip(POPULATIONS, [0.5, 0.75, 0.5]))               # shaded band: density > f x peak
UNIFIED_BOXES = {"FSRQ-like": (-2.5, 3), "Transition": (4.6, 8.2), "BL Lac-like": (5, 2)}
UNIFIED_FEATURES = {"PL_Index": r"$\Gamma$", "Redshift": "$z$", "logLd": r"$\log L_\mathrm{disk}$", "CD": "CD"}
LIMITS = dict(xlim=(-6.5, 13), ylim=(-0.5, 13))


# --- helpers

def _ax(ax, figsize=(10, 8)):
    """ax, or the axes of a new figure of size figsize if ax is None."""
    return plt.subplots(figsize=figsize)[1] if ax is None else ax


def _xy(cat):
    """Coordinates (embeddings_0, embeddings_1) of the sources in the latent space, array (N, 2)."""
    return cat[EMBEDDING_COLUMNS].to_numpy()


def _latent_axes(ax):
    """Axis labels and tick size of a latent-space panel; returns ax."""
    ax.set_xlabel(r"$\mathrm{UMAP}_1$", fontsize=FS)
    ax.set_ylabel(r"$\mathrm{UMAP}_2$", fontsize=FS)
    ax.tick_params(labelsize=FS - 4)
    return ax


def _dot(color, label):
    """Legend entry: a round marker of the given colour and label."""
    return Line2D([0], [0], marker="o", color="w", markerfacecolor=color, markeredgecolor="k", markersize=12, label=label)


def zones(ax, transition_label="Transition"):
    """The paper's three zones (ellipses), with their label and arrow."""
    for name, z in ELLIPSES.items():
        ax.add_patch(Ellipse(z["xy"], z["width"], z["height"], edgecolor="black", facecolor=z["color"],
                             linestyle="--", linewidth=1.2, alpha=0.2))
        ax.annotate(transition_label if name == "Transition" else name, xy=z["xy"], xytext=z["label_xy"],
                    arrowprops=dict(arrowstyle="->", lw=1.5, color="black"), fontsize=FS,
                    bbox=dict(facecolor="white", alpha=0.85, boxstyle="round,pad=0.3"), ha="center", va="center")
    return ax


def highlight(ax, cat, names, offsets=None):
    """Star and name (ASSOC1) of the sources names; offsets: {name: (dx, dy)} in points."""
    xy = _xy(cat)
    for name in names:
        idx = np.flatnonzero(cat["ASSOC1"].to_numpy() == name)
        if not len(idx):
            continue
        x, y = xy[idx[0]]
        dx, dy = (offsets or {}).get(name, (5, 5))
        ax.scatter(x, y, marker="*", s=350, c="gold", edgecolor="black", linewidth=1.5, zorder=10)
        ax.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=FS - 4, fontweight="bold",
                    ha="left" if dx >= 0 else "right", color="midnightblue", zorder=11,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="black", lw=1.2, alpha=0.85))
    return ax


# --- latent space (figures 1 to 5, 7, 9, 10)

def test_sample(xy_test, y_test, ax=None, with_zones=True):
    """Figure 1, left: the test sample (on which the projection is fitted), by true class."""
    ax = _ax(ax)
    ax.scatter(*xy_test.T, c=np.where(y_test == 1, "crimson", "royalblue"), s=60, edgecolor="k", linewidth=0.5, alpha=0.7)
    ax.legend(handles=[_dot("crimson", "FSRQ"), _dot("royalblue", "BL Lac")], title="True class", fontsize=FS - 6,
              title_fontsize=FS - 6, loc="lower left")
    if with_zones:
        zones(ax)
    return _latent_axes(ax)


def bcus(cat, ax=None, with_zones=True):
    """Figure 1, right: the BCUs projected into the same space."""
    ax = _ax(ax)
    ax.scatter(*_xy(cat)[cat["CLASS"].to_numpy() == "BCU"].T, color="gray", s=100, edgecolors="k", alpha=0.5)
    ax.set(**LIMITS)
    if with_zones:
        zones(ax)
    return _latent_axes(ax)


def pbll(cat, ax=None):
    """Figure 2: all sources, colour = P_BLL."""
    ax = _ax(ax)
    sc = ax.scatter(*_xy(cat).T, c=cat["BLL_Proba"], cmap="coolwarm", s=100, edgecolors="k", alpha=0.6)
    cbar = ax.figure.colorbar(sc, ax=ax)
    cbar.set_label(r"$P_{BLL}$", fontsize=FS)
    cbar.ax.tick_params(labelsize=FS - 4)
    return _latent_axes(ax)


def populations(cat, ax=None, bins=P_BLL_BINS):
    """Figure 5, left: the three P_BLL populations."""
    ax = _ax(ax)
    lo, hi = bins[1], bins[2]
    labels = [rf"$P_{{BLL}} < {lo}$", rf"${lo} \leq P_{{BLL}} \leq {hi}$", rf"$P_{{BLL}} > {hi}$"]
    for name, label in zip(POPULATIONS, labels):
        m = population_mask(cat["BLL_Proba"], name, bins)
        ax.scatter(*_xy(cat)[m].T, color=POP_COLORS[name], s=100, edgecolors="k", alpha=0.6, label=label)
    ax.legend(fontsize=FS - 4, loc="lower left")
    return _latent_axes(ax)


def categories(cat, ax=None, with_zones=True):
    """Figure 3: FSRQs, BL Lacs, and BCUs according to their population."""
    ax = _ax(ax)
    colors = category(cat).map({name: color for name, (color, _) in CATEGORY_STYLE.items()})
    ax.scatter(*_xy(cat).T, c=colors, s=100, edgecolors="k", alpha=0.6)      # catalogue order: classes mixed
    ax.legend(handles=[_dot(color, label) for color, label in CATEGORY_STYLE.values()], fontsize=FS - 6, loc="lower left")
    ax.set(**LIMITS)
    if with_zones:
        zones(ax)
    return _latent_axes(ax)


def feature(cat, name, ax=None, log=True, cmap="coolwarm"):
    """Figures 4 and 7: colour = one property (in log10 if log); sources without a value are not drawn."""
    ax = _ax(ax)
    v = cat[name].astype(float).replace(0, np.nan)
    v = np.log10(v) if log else v
    ok = v.notna().to_numpy()
    sc = ax.scatter(*_xy(cat)[ok].T, c=v[ok], cmap=cmap, s=100, edgecolors="k", alpha=0.7)
    cbar = ax.figure.colorbar(sc, ax=ax)
    label = name.replace("_", r"\_")
    cbar.set_label(rf"$\log_{{10}}(\mathrm{{{label}}})$" if log else name, fontsize=FS)
    cbar.ax.tick_params(labelsize=FS - 4)
    return _latent_axes(ax)


def redshift(cat, ax=None):
    """Figure 4: redshift in bins of log10(z); sources without a redshift are not drawn."""
    ax = _ax(ax)
    logz = np.log10(cat["Redshift"].astype(float)).to_numpy()
    k = np.digitize(logz, Z_LOG_BINS) - 1
    for i, color in enumerate(Z_COLORS):
        m = (k == i) & ~np.isnan(logz)
        ax.scatter(*_xy(cat)[m].T, color=color, s=100, edgecolors="k", alpha=0.7)
    cmap = ListedColormap(Z_COLORS)
    cbar = ax.figure.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=BoundaryNorm(Z_LOG_BINS, cmap.N)), ax=ax,
                              ticks=Z_LOG_BINS[:-1])
    cbar.set_label(r"$\log_{10}(z)$", fontsize=FS)
    cbar.ax.tick_params(labelsize=FS - 4)
    return _latent_axes(ax)


def sed_class(cat, ax=None):
    """Figure 4: SED class (LSP / ISP / HSP, UNK if unknown)."""
    ax = _ax(ax)
    order = list(SED_COLORS)
    idx = cat["SED_class"].fillna("UNK").map({c: i for i, c in enumerate(order)})
    cmap = ListedColormap(list(SED_COLORS.values()))
    norm = BoundaryNorm(np.arange(len(order) + 1) - 0.5, len(order))
    ax.scatter(*_xy(cat).T, c=idx, cmap=cmap, norm=norm, s=100, edgecolors="k", alpha=0.7)
    cbar = ax.figure.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), ax=ax, ticks=range(len(order)))
    cbar.ax.set_yticklabels(order)
    cbar.set_label("SED class", fontsize=FS)
    cbar.ax.tick_params(labelsize=FS - 4)
    return _latent_axes(ax)


def sources(cat, names, label, ax=None, with_zones=True):
    """Figure 10: the sources names (4FGL Source_Name) in green, the others in grey."""
    ax = _ax(ax)
    m = cat["Source_Name"].isin(names).to_numpy()
    ax.scatter(*_xy(cat)[~m].T, c="lightgray", s=100, edgecolors="k", alpha=0.3)
    ax.scatter(*_xy(cat)[m].T, c="forestgreen", s=100, edgecolors="k", alpha=0.9)
    ax.legend(handles=[_dot("forestgreen", label), _dot("lightgray", "Other blazars")], fontsize=FS - 4, loc="lower left")
    if with_zones:
        zones(ax)
    return _latent_axes(ax)


def unified(cat, ax=None, bins=P_BLL_BINS):
    """Figure 9: the three populations and, for each, the mean ± 1 sigma interval of the properties
    that set them apart (computed here, on the sources where the property is known)."""
    ax = _ax(ax, figsize=(12, 10))
    for name in POPULATIONS:
        m = population_mask(cat["BLL_Proba"], name, bins)
        ax.scatter(*_xy(cat)[m].T, c=POP_COLORS[name], s=100, edgecolors="k", alpha=0.6)
    zones(ax, transition_label="Changing-look blazars (CLBs)")
    box = intervals(cat, UNIFIED_FEATURES, bins)
    for name, xy in UNIFIED_BOXES.items():
        text = "\n".join(f"{lab}: [{box.loc[name, (f, '-1sigma')]:.2f}, {box.loc[name, (f, '+1sigma')]:.2f}]"
                         for f, lab in UNIFIED_FEATURES.items())
        ax.annotate(text, xy=xy, fontsize=FS - 4, ha="center", va="center",
                    bbox=dict(facecolor="white", boxstyle="round,pad=0.5", alpha=0.85))
    labels = [f"< {bins[1]} (FSRQ)", f"{bins[1]} - {bins[2]} (CLB)", f"> {bins[2]} (BL Lac)"]
    ax.legend(handles=[_dot(POP_COLORS[n], l) for n, l in zip(POPULATIONS, labels)], title=r"$P_{BLL}$",
              fontsize=FS - 4, title_fontsize=FS - 4, loc="lower left", frameon=False)
    return _latent_axes(ax)


# --- distributions per population (figures 5, 6, 8)

def density(cat, name, ax=None, log=False, xlim=None, bins=P_BLL_BINS):
    """KDE of a property for each population, high-density band shaded. log: plot log10 of the
    property (values > 0 only)."""
    ax = _ax(ax)
    palette = sns.color_palette("husl", len(POPULATIONS))
    lo, hi = bins[1], bins[2]
    labels = [rf"$P_{{BLL}} < {lo}$", rf"${lo} \leq P_{{BLL}} \leq {hi}$", rf"$P_{{BLL}} > {hi}$"]
    df = cat.dropna(subset=[name, "BLL_Proba"])
    top = 0.0
    for pop, color, label in zip(POPULATIONS, palette, labels):
        v = df.loc[population_mask(df["BLL_Proba"], pop, bins), name].astype(float)
        v = np.log10(v[v > 0]) if log else v
        sns.kdeplot(v, bw_adjust=0.8, color=color, label=label, linewidth=2, ax=ax)
        x, y = ax.get_lines()[-1].get_data()
        band = y > KDE_BAND[pop] * y.max()
        ax.fill_between(x[band], 0, y[band], color=POP_COLORS[pop], alpha=0.2, zorder=0)
        ax.text(x[np.argmax(y)], 1.02 * y.max(), POP_SHORT[pop], color=POP_COLORS[pop], fontsize=FS - 2,
                ha="center", va="bottom", weight="bold")
        top = max(top, y.max())
    ax.set_ylim(0, 1.15 * top)                                    # room for the labels
    ax.set_xlabel(rf"$\log_{{10}}$({name})" if log else name, fontsize=FS)
    ax.set_ylabel("Density", fontsize=FS)
    ax.tick_params(labelsize=FS - 4)
    ax.legend(fontsize=FS - 6)
    if xlim is not None:
        ax.set_xlim(xlim)
    return ax


# --- central engine (figures 7 and 8): disk luminosity and Compton dominance (Paliya et al. 2021)

def central_engine(cat, axes=None, log_of_log=True):
    """Figure 7: colour = disk luminosity (left) and Compton dominance (right); sources without a value
    are not drawn. As in the paper, both are in log10: log10(logLd) and log10(CD). logLd is already
    log10(L_disk / erg s^-1): log_of_log=False plots it as is."""
    if axes is None:
        axes = plt.subplots(1, 2, figsize=(22, 8))[1]
    feature(cat, "logLd", axes[0], log=log_of_log, cmap="cool")
    feature(cat, "CD", axes[1], log=True, cmap="cool")
    return axes


def central_engine_densities(cat, axes=None, log_of_log=True, bins=P_BLL_BINS):
    """Figure 8: KDE of the disk luminosity (left) and of the Compton dominance (right) for each
    population, in log10 as in the paper: log10(logLd) and log10(CD); log_of_log: see central_engine."""
    if axes is None:
        axes = plt.subplots(1, 2, figsize=(22, 9))[1]
    density(cat, "logLd", axes[0], log=log_of_log, bins=bins)
    density(cat, "CD", axes[1], log=True, bins=bins)
    return axes


# --- classification (figures B.1, C.2 and C.4 of the appendices)

def feature_distributions(X, features, ax=None):
    """Not in the paper: distribution of each feature after transformation (log10 + standardisation)."""
    ax = _ax(ax, figsize=(12, 6))
    for k, name in enumerate(features):
        sns.kdeplot(X[:, k], label=name, linewidth=2, ax=ax)
    ax.set_xlabel("Feature values (log10 + standardisation)", fontsize=FS - 4)
    ax.set_ylabel("Density", fontsize=FS - 4)
    ax.legend(title="Features", fontsize=FS - 8)
    ax.grid(True, linestyle="--", alpha=0.5)
    return ax


def importances(table, axes=None, title=None):
    """Figure B.1: permutation importance of each feature, one panel per metric."""
    if axes is None:
        axes = plt.subplots(1, table.shape[1], figsize=(8 * table.shape[1], 6))[1]
    for ax, metric in zip(axes, table.columns):
        s = table[metric].sort_values()
        ax.barh(s.index, s.values, color=sns.color_palette("viridis", len(s))[::-1])
        ax.set_xlabel(metric, fontsize=FS - 2, fontweight="bold")
        ax.tick_params(labelsize=FS - 6)
    if title:
        axes[0].figure.suptitle(title, fontsize=FS)
    return axes


def pbll_test(p_bll, y, thresholds, ax=None):
    """Figure C.2: P_BLL of the true BL Lacs and FSRQs of the test sample, and the thresholds derived from their KDEs."""
    ax = _ax(ax, figsize=(10, 6))
    p_bll, y = np.asarray(p_bll), np.asarray(y)
    sns.histplot(p_bll[y == 0], bins=40, color="royalblue", alpha=0.6, label="True BL Lac", edgecolor=None, ax=ax)
    sns.histplot(p_bll[y == 1], bins=40, color="crimson", alpha=0.6, label="True FSRQ", edgecolor=None, ax=ax)
    t_fsrq, t_bll = thresholds
    ax.axvline(t_bll, color="royalblue", linestyle=":", linewidth=2, label=f"BL Lac threshold ({t_bll:.2f})")
    ax.axvline(t_fsrq, color="crimson", linestyle=":", linewidth=2, label=f"FSRQ threshold ({t_fsrq:.2f})")
    ax.set_xlabel(r"$P_{BLL}$", fontsize=FS - 2)
    ax.set_ylabel("Number of sources", fontsize=FS - 2)
    ax.legend(fontsize=FS - 8, loc="upper center")
    return ax


def bcu_uncertainty(p_mean, p_std, ax=None, max_std=BCU_MAX_UNCERTAINTY, bounds=(P_BLL_BINS[1], BCU_BLL_THRESHOLD)):
    """Figure C.4: bootstrap P_BLL of the BCUs and its uncertainty; boxes of the confidently classified BCUs
    (see BCU_BLL_THRESHOLD in config.py). The paper's parabolic fit is not drawn."""
    ax = _ax(ax, figsize=(10, 6))
    ax.scatter(p_mean, p_std, s=20, c="gray", alpha=0.6, edgecolors="none")
    lo, hi = bounds
    ax.add_patch(plt.Rectangle((0, 0), lo, max_std, fill=False, edgecolor="red", lw=2, label=rf"$P_{{BLL}} < {lo}$"))
    ax.add_patch(plt.Rectangle((hi, 0), 1 - hi, max_std, fill=False, edgecolor="blue", lw=2, label=rf"$P_{{BLL}} > {hi}$"))
    ax.set_xlabel(r"$P_{BLL}$ (bootstrap mean)", fontsize=FS - 2)
    ax.set_ylabel(r"$\sigma(P_{BLL})$", fontsize=FS - 2)
    ax.legend(fontsize=FS - 6)
    return ax
