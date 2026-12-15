"""Compare two signals and inspect model errors on a shared time axis."""

import numpy as np
import plotops


# %% Each source has shape (samples, signals).
t = np.linspace(0, 10, 501)
model = np.column_stack([
    20 + 4 * np.sin(2 * np.pi * 0.3 * t),
    8 * np.cos(2 * np.pi * 0.2 * t),
])
rng = np.random.default_rng(42)
measured = model + rng.normal(scale=[0.35, 0.6], size=model.shape)
measured[:, 1] += 2 * np.exp(-((t - 6) / 0.7)**2)

# %% Create the entire grid once. Zooming in any panel updates all four.
fig_out = plotops.subplots(
    2, 2,
    layout_kwargs={"subsize": (3.5, 6.5), "marg_h": (1.5, 1.6)},
    xlabel="Time [s]",
    ylabel=["Drag [N]", "Drag error [N]", "Lift [N]", "Lift error [N]"],
    sharex=True,
)
axes = fig_out["axes"]

# %% Draw the standard comparison in the left column.
comparison = plotops.multiplot(
    t, [measured, model],
    signal_axis=1,
    axes=axes[:, 0],
    labels=["Measured", "Model"],
    linewidth=[0.7, 1.4],
    finish=False,
)

# %% Add custom residuals on the right, then collect one figure legend.
for ax, error in zip(axes[:, 1], (measured - model).T):
    ax.axhline(0, color="0.35", linewidth=0.8)
    ax.scatter(t, error, s=3, color="#00866b", label="Measured - model")

plotops.finish(fig_out, legend_kwargs={"frameon": False})
plotops.savefig(fig_out, "plot_example_5")
