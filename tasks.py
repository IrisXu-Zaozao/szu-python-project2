"""Complete the four original visualization tasks. Keep plotting separate from fitting.

All text inside the figures is English on purpose: Matplotlib's default fonts
have no Chinese glyphs, so Chinese labels would be drawn as empty squares.
"""
import numpy as np

# Palette shared by every figure: pale region fills, strong dots for real flowers.
PASTEL = ["#F7D6D6", "#CFE8D5", "#CFDCF5"]   # predicted class 0 / 1 / 2
POINTS = ["#C0392B", "#1E8449", "#1F4E9C"]    # measured setosa / versicolor / virginica
SPECIES = ["setosa", "versicolor", "virginica"]
REGION_LEVELS = [-0.5, 0.5, 1.5, 2.5]        # three integer labels -> three bands


def _style_2d(ax, show_ylabel=True):
    """Same axes, units and limits for every 2D panel, so figures compare fairly."""
    ax.set_xlim(0.6, 7.3)
    ax.set_ylim(-0.1, 2.8)
    ax.set_xlabel("petal length $x_3$ (cm)")
    if show_ylabel:
        ax.set_ylabel("petal width $x_4$ (cm)")


# Task #1, slides 43-46 -- 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    # Background: the winning species at every probe on the (length, width) grid.
    ax.contourf(xx, yy, region, levels=REGION_LEVELS, colors=PASTEL, alpha=0.6)
    # Thin dark lines mark where the winning class switches.
    ax.contour(xx, yy, region, levels=[0.5, 1.5], colors="#4A4A4A", linewidths=1.1)
    # Foreground: the 150 measured flowers, coloured by their true species.
    for k, name in enumerate(SPECIES):
        m = y == k
        ax.scatter(X[m, 0], X[m, 1], s=26, c=POINTS[k], edgecolors="white",
                   linewidths=0.6, label=name, zorder=3)
    _style_2d(ax)
    ax.set_title("Predicted regions (background) vs measured flowers (dots)")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)


# Task #1, slides 47-49 -- probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # One panel per species. All panels share the same 0..1 colour scale.
    levels = np.linspace(0, 1, 11)
    for k, ax in enumerate(axes):
        layer = probabilities[..., k]              # (120, 160) for class k
        im = ax.contourf(xx, yy, layer, levels=levels, cmap="viridis",
                         vmin=0, vmax=1)
        _style_2d(ax, show_ylabel=(k == 0))
        ax.set_title("P(%s)" % class_names[k], fontsize=11)
        cb = ax.figure.colorbar(im, ax=ax, ticks=[0, 0.5, 1], shrink=0.85)
        cb.set_label("prob.", fontsize=8)
        cb.ax.tick_params(labelsize=8)


# Task #2, slides 50-52 -- binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # For a two-class logistic model: s = w2*x2 + w3*x3 + w4*x4 + b,
    # P(virginica) = 0.5 exactly when s = 0. Solve that plane for x4.
    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]
    g2 = np.linspace(X[:, 0].min() - 0.15, X[:, 0].max() + 0.15, 18)
    g3 = np.linspace(X[:, 1].min() - 0.15, X[:, 1].max() + 0.15, 18)
    a2, a3 = np.meshgrid(g2, g3)
    a4 = -(w2 * a2 + w3 * a3 + b) / w4
    ax.plot_surface(a2, a3, a4, color="#8FA0B8", alpha=0.35, linewidth=0,
                    antialiased=True)
    # The 100 measured versicolor / virginica flowers sit around the plane.
    for k, (label, color) in enumerate(zip(["versicolor", "virginica"], POINTS[1:])):
        m = y == k + 1
        ax.scatter(X[m, 0], X[m, 1], X[m, 2], s=22, c=color,
                   edgecolors="white", linewidths=0.5, depthshade=False,
                   label=label)
    ax.set_xlabel("sepal width $x_2$ (cm)")
    ax.set_ylabel("petal length $x_3$ (cm)")
    ax.set_zlabel("petal width $x_4$ (cm)")
    ax.set_zlim(X[:, 2].min() - 0.25, X[:, 2].max() + 0.25)
    ax.set_title("Plane where P(virginica) = 0.5")
    ax.legend(loc="upper left", fontsize=8)


# Task #3, slide 53 -- probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # 11 x 15 x 11 = 1815 probes spanning the three measured feature ranges.
    g2 = np.linspace(X[:, 0].min() - 0.1, X[:, 0].max() + 0.1, 11)
    g3 = np.linspace(X[:, 1].min() - 0.1, X[:, 1].max() + 0.1, 15)
    g4 = np.linspace(X[:, 2].min() - 0.1, X[:, 2].max() + 0.1, 11)
    a2, a3, a4 = np.meshgrid(g2, g3, g4, indexing="ij")
    probes = np.c_[a2.ravel(), a3.ravel(), a4.ravel()]
    # model.classes_ == [1, 2] -> column 1 is P(virginica), not column 2.
    q = model.predict_proba(probes)[:, 1]
    sc = ax.scatter(probes[:, 0], probes[:, 1], probes[:, 2], c=q,
                    cmap="coolwarm", vmin=0, vmax=1, s=9, alpha=0.45,
                    depthshade=False)
    # Outlined circles mark the measured flowers on top of the probe volume.
    for k in (0, 1):
        m = y == k + 1
        ax.scatter(X[m, 0], X[m, 1], X[m, 2], s=30, facecolors="none",
                   edgecolors="#1A1A1A", linewidths=0.9, depthshade=False)
    ax.set_xlabel("sepal width $x_2$ (cm)")
    ax.set_ylabel("petal length $x_3$ (cm)")
    ax.set_zlabel("petal width $x_4$ (cm)")
    ax.set_title("P(virginica) on a 3D probe grid (outlined = measured)")
    cb = ax.figure.colorbar(sc, ax=ax, shrink=0.6, pad=0.12, ticks=[0, 0.5, 1])
    cb.set_label("P(virginica)", fontsize=9)


# Task #4, slides 54-57 -- optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    """Draw one saved (W, b) state. `grid` holds standardized probes.

    The axes limits are set by extension.py before this call, so rebuilding
    the centimetre grid from get_xlim()/get_ylim() lines up with those probes.
    """
    W, b = state
    scores = grid @ W + b                       # (N, 3) class scores
    region = scores.argmax(axis=1).reshape(shape)
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    gx = np.linspace(xmin, xmax, shape[1])
    gy = np.linspace(ymin, ymax, shape[0])
    mx, my = np.meshgrid(gx, gy)
    ax.contourf(mx, my, region, levels=REGION_LEVELS, colors=PASTEL, alpha=0.6)
    ax.contour(mx, my, region, levels=[0.5, 1.5], colors="#4A4A4A",
               linewidths=1.0)
    for k in range(3):
        m = y == k
        ax.scatter(X[m, 0], X[m, 1], s=13, c=POINTS[k],
                   edgecolors="white", linewidths=0.4, zorder=3)
    ax.set_xlabel("petal length $x_3$ (cm)")
    ax.set_ylabel("petal width $x_4$ (cm)")
