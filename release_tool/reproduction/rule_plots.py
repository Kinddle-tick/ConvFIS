"""Rule activation, consequent dynamics and trajectory assignments in Figures 6-8."""

import networkx as nx
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy.stats import linregress


def pearson_calculate(rule_firing_levels):
    n = rule_firing_levels.shape[-1]
    if n == 1:
        return np.ones((1, 1)), 1.0, 1.0
    if len(rule_firing_levels) < 2:
        return np.full((n, n), np.nan), np.nan, np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        corr_matrix = np.corrcoef(rule_firing_levels, rowvar=False)
    avg_pearson = np.mean(np.abs(corr_matrix))
    avg_pearson_non_diag = (avg_pearson * n**2 - n) / (n**2 - n)
    return corr_matrix, avg_pearson, avg_pearson_non_diag


def plot_rule_correlations(ax1, ax2, rule_firing_levels, plot_temp, edge_display_weight_threshold=0.2):
    """Draw both panels from the same unnormalized firing levels."""
    corr_matrix, avg_pearson, avg_pearson_non_diag = pearson_calculate(rule_firing_levels)
    n = len(corr_matrix)
    fig = ax1.figure
    if not np.isfinite(corr_matrix).any():
        for ax in (ax1, ax2):
            ax.text(0.5, 0.5, "Insufficient variation for Pearson correlation",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
        return corr_matrix, avg_pearson, avg_pearson_non_diag

    cmap = LinearSegmentedColormap.from_list('custom_cmap',
                                             ['#FF0000', '#FFFFFF', '#00A1FF'],
                                             N=256)
    # Use individual SVG cells, with rule 1 at the lower left.
    edges = np.arange(n + 1) + 0.5
    im = ax1.pcolormesh(edges, edges, corr_matrix, cmap=cmap, vmax=1, vmin=-1)
    ax1.set_aspect("equal")

    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04,
                        ticks=[-1, -0.5, 0, 0.5, 1])
    cbar.set_label('Pearson Correlation', rotation=270, labelpad=10)
    cbar.solids.set_rasterized(False)

    tick_step = max(1, n // 8)
    ax1.set_xticks(range(1, n + 1, tick_step))
    ax1.set_yticks(range(1, n + 1, tick_step))
    ax1.set_xlabel('Rule id', fontsize=plot_temp.params["fontsize.label"])
    ax1.set_ylabel('Rule id', fontsize=plot_temp.params["fontsize.label"])

    variables = [f'Rule{i + 1:02d}' for i in range(n)]
    colors = plot_temp.color_palette(n=n)

    G = nx.Graph()

    firing_level = rule_firing_levels / np.sum(rule_firing_levels, axis=1, keepdims=True)
    rule_power = np.mean(firing_level, axis=0)
    for i, var in enumerate(variables):
        node_size = 1 + 199 * rule_power[i] / max(rule_power)
        G.add_node(var, size=node_size, color=colors[i])

    for i in range(n):
        for j in range(i + 1, n):
            weight = corr_matrix[i, j]
            if abs(weight) > edge_display_weight_threshold:
                edge_width = 0.2 + 2 * abs(weight)
                edge_style = 'solid' if weight > 0 else 'dashed'
                G.add_edge(variables[i], variables[j],
                           weight=weight,
                           width=edge_width,
                           style=edge_style,
                           color='#1f77b4' if weight > 0 else '#d62728')

    pos = nx.spring_layout(G, k=0.25, iterations=200, seed=42)

    node_sizes = [G.nodes[node]['size'] for node in G.nodes]
    node_colors = [G.nodes[node]['color'] for node in G.nodes]
    nx.draw_networkx_nodes(G, pos, ax=ax2,
                           node_size=node_sizes,
                           node_color=node_colors,
                           edgecolors='white',
                           linewidths=1,
                           alpha=0.9)

    for style in ("solid", "dashed"):
        edges = [(u, v) for u, v, data in G.edges(data=True) if data["style"] == style]
        if edges:
            nx.draw_networkx_edges(G, pos, ax=ax2, edgelist=edges, style=style, alpha=0.5,
                                   width=[G.edges[edge]["width"] for edge in edges],
                                   edge_color=G.edges[edges[0]]["color"])

    legend_elements = []
    if n <= 18:
        for i, var in enumerate(variables):
            legend_elements.append(Line2D([0], [0],
                                          marker='o',
                                          color='w',
                                          markerfacecolor=colors[i],
                                          markersize=8,
                                          label=var))

    legend_elements.append(Line2D([0], [0],
                                  color='#1f77b4',
                                  lw=2,
                                  label='Positive Correlation'))
    legend_elements.append(Line2D([0], [0],
                                  color='#d62728',
                                  lw=2,
                                  linestyle='dashed',
                                  label='Negative Correlation'))

    ax2.legend(handles=legend_elements,
               loc='center',
               bbox_to_anchor=(0.5, -0.06),
               ncol=6 if n <= 18 else 2,
               fontsize=7,
               frameon=True,
               framealpha=0.9)

    ax2.grid(True, linestyle='--', alpha=0.1)
    ax2.axis('off')
    ax2.set_aspect("equal")
    return corr_matrix, avg_pearson, avg_pearson_non_diag


def plot_consequent_diffusion(density_ax, msd_ax, tracks, *, n_lags=None):
    """Draw Figure 7 distributions and fits, retaining all output channels in the norms."""
    lags = (1, 2, 4, 8, 16, 32)
    for lag, color in zip(lags, plt.cm.viridis(np.linspace(0, 1, 11))):
        distance = np.linalg.norm(tracks[:, lag:] - tracks[:, :-lag], axis=-1)
        density, edges = np.histogram(distance, bins=50, density=True)
        centers = (edges[1:] + edges[:-1]) / 2
        keep = density > 0
        density_ax.plot(centers[keep], density[keep], color=color, alpha=0.7, label=f"Δt={lag}")
    density_ax.set_xlabel("Displacement")
    density_ax.legend(loc="upper left", fontsize=7)
    inset = density_ax.inset_axes([0.58, 0.57, 0.4, 0.4])
    inset.plot(tracks[:, :, 0].T, tracks[:, :, 1].T, alpha=0.7, linewidth=0.5)
    inset.set_aspect("equal", adjustable="datalim")
    inset.set_axis_off()

    last = tracks.shape[1] - 1
    lag = np.arange(1, last + 1)
    if n_lags is not None:
        lag = np.unique(np.logspace(0, np.log10(last), n_lags).astype(int))
    # Average squared displacements across all trajectories and valid starting points.
    msd = np.array([
        np.square(tracks[:, step:] - tracks[:, :-step]).sum(axis=-1).sum(axis=1).mean(dtype=np.float64)
        / (tracks.shape[1] - step) for step in lag
    ])
    x, y = np.log(lag), np.log(msd)
    msd_ax.plot(x, y, "o-", alpha=0.6, markersize=3, label="MSD")
    for independent, name, color in ((x, "Power", "#d62728"), (lag, "Exponential", "#ff7f0e")):
        fit = linregress(independent, y)
        label = f"{name} fit, slope={fit.slope:.3f}, R²={fit.rvalue ** 2:.2f}"
        msd_ax.plot(x, fit.slope * independent + fit.intercept, "--", color=color, label=label)
    msd_ax.set_xlabel("ln(Δt)")
    msd_ax.legend(fontsize=7)
    return lag, msd


def dominant_rule_indices(weights, limit=None):
    """Assign each window to its strongest rule, keeping highest weights first."""
    winners = weights.argmax(axis=1)
    result = {}
    for rule in np.unique(winners):
        indices = np.flatnonzero(winners == rule)
        order = np.argsort(weights[indices, rule])[::-1]
        result[rule] = indices[order[:limit]]
    return result


def plot_rule_assignments(ax, samples, weights, palette, cap=1000):
    """Draw the selected longitude/latitude windows for one Figure 8 epoch."""
    selected = dominant_rule_indices(weights, cap)
    for rule, indices in selected.items():
        ax.add_collection(LineCollection(samples[indices, :, :2], colors=palette[rule],
                                         linewidths=0.6, alpha=0.8, zorder=-int(rule)))
    ax.set_xlim(samples[..., 0].min(), samples[..., 0].max())
    ax.set_ylim(samples[..., 1].min(), samples[..., 1].max())
    ax.set_aspect("equal")
    ax.set_xlabel("Longitude (°)")
    return selected
