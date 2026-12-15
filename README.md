# plotops

Structured plotting utilities built on top of matplotlib.

`plotops` provides:

- Reproducible subplot layouts with cm-based sizing
- Clean multi-source plotting helpers
- Publication-ready export utilities
- Interactive workflow tools such as log toggle, pop-out, and tiling

Designed for engineering and scientific workflows where layout consistency matters.

Use the package name directly in code:

```python
import plotops
```

Prefer `plotops` over shortened aliases such as `po` or `pops` so examples and project code use one consistent namespace.

## Install

```bash
pip install plotops
```

Current runtime dependencies:

- `numpy`
- `matplotlib`
- `mplcursors`
- `PyQt5`

## Core Modules

### `plotops.figure`

Layout and figure control:

- `layout()` computes figure size and normalized layout parameters
- `subplot()` creates tightly controlled subplot grids as a 2D axes array and can apply labels, log scaling, limits, and grids; `ylabel` may be a single string, one label per row, or one label per axis in row-major order
- `subplots()` combines `layout()` and `subplot()` in one setup call and returns the figure, axes, positions, and layout
- `finish()` applies standard post-plot finishing for custom subplot workflows
- `axistight()` applies MATLAB-style axis padding
- `size()` resizes and repositions the figure window
- `tile()` tiles all open figures on screen
- `close()` closes all open figures by default, or a specific matplotlib figure target when supplied
- `log_toggle()` toggles linear and log scale interactively
- `enable_popout()` pops the active axes into a new figure

### `plotops.plot`

High-level plotting utilities:

- `plotxy()` creates multi-source row-wise plots and accepts `suptitle=...`
- `plot_timefreq()` creates 2-column time/FFT subplot grids and supports the same common plotting arguments as `plotxy()` such as `suptitle=...`, plus time/FFT-specific options
- `plot3d()` flattens 3D matrix data into structured subplot layouts
- `corr()` converts covariance matrices to correlation plots
- `surfiso()` plots triangulated 3D surfaces with isolines

`plotxy(..., return_all=True)` returns all generated figures, axes groups, and line groups when one call spans multiple figures.

`plotxy()` accepts either one shared x-array per source or one x-array per subplot row, which allows wrappers such as `plot_timefreq()` to reuse the same legend and layout behavior.

The top-level alias `plotops.multiplot(...)` points to `plotxy()`, so it also supports `suptitle=...`.

### `plotops.legacy`

Legacy APIs are kept in `plotops.legacy` so older workflows remain available without crowding the main modules.

## Quickstart

```python
import numpy as np
import plotops

x1 = np.linspace(0, 10, 100)
x2 = np.linspace(0, 10, 400)
y1 = 20 * np.cos(x1) + 40
y2 = 20 * np.sin(x2) + 50

fig_out = plotops.multiplot(
    [x1, x2], [y1, y2],
    labels=["Case A", "Case B"],
    xlabel="Time [s]", ylabel="Force [N]",
    layout_kwargs={"subsize": (4, 10)},
)

plotops.savefig(fig_out, "comparison", formats=["pdf", "png"])
```

## Moving between standard and custom plots

Start with the simplest call that draws your data. The same result dictionary
works with `finish()` and `savefig()` throughout.

- **Standard comparison** - `multiplot()` finishes automatically. Use
  `signal_axis=1` for sources shaped `(samples, signals)`. The default is
  `(signals, samples)`. Both orientations work with `plot_timefreq()`.
- **Add a reference or annotation** - defer finishing until all artists exist.
- **Mix plot types** - create the grid once, draw into a slice with `axes=`,
  then finish the parent result to collect legend entries across the full grid.

```python
fig_out = plotops.multiplot(
    [x1, x2], [y1, y2], labels=["Case A", "Case B"],
    xlabel="Time [s]", ylabel="Force [N]", finish=False,
)
ax = fig_out["axes"][0, 0]
ax.axhline(60, color="black", linestyle="--", label="Limit")
plotops.finish(fig_out, legend_kwargs={"frameon": False, "ncol": 3})
```

For a comparison beside a custom scatter plot, reuse the quickstart arrays.

```python
fig_out = plotops.subplots(
    1, 2, sharey="row", xlabel="Time [s]", ylabel="Force [N]",
)
axes = fig_out["axes"]
comparison = plotops.multiplot(
    [x1, x2], [y1, y2], labels=["Case A", "Case B"],
    axes=axes[:, 0], finish=False,
)
axes[0, 1].scatter(x1[::5], y1[::5], label="Samples")
plotops.finish(fig_out)
plotops.savefig(fig_out, "mixed")
```

Pass one existing axis per signal, all in the same figure. A 1D slice is
treated as a column by default. Keep both dimensions with `axes[0:1, :]` for a
row. Existing axes already have a layout. Omit both layout arguments. Use
`comparison["lines"]` to edit the lines in the slice. See the
[runnable two-row example](examples/example5.py) for shared time axes and residuals.

![Measured and modeled forces with residuals on the right](examples/mixed_preview.png)

## Options and results

| Option | Behavior |
|---|---|
| `layout_kwargs={"subsize": (3, 8)}` | Compute the layout from the actual grid. Sizes use (height, width) in cm. |
| `fig_layout=layout` | Reuse a dictionary from `plotops.layout()`. Choose one layout argument. Older `layout_kwargs=layout` calls still work. |
| `sharex`, `sharey` | Use `True` for the whole grid, `"row"` or `"col"` to link within groups, or `False` for independent axes. Linked axes share scales, limits and zoom. Use `sharex="col"` for time and FFT. |
| `grid`, `xlim`, `ylim` | Apply settings globally or per panel in row-major order. |
| `color`, `linestyle`, `linewidth` | Pass a single style or one per source. An RGB or RGBA tuple is one color. |
| `ylabel` | Pass one string or one per signal. Custom grids also accept one per row. |
| `tight="auto"` | Preserve fixed limits and tighten automatic dimensions. With fixed x-limits, unshared line plots fit visible samples. Use `True` to force autoscaling or `False` to skip it. Limits passed to `finish()` take precedence. |
| `interactive=False`, `cursor=False` | Skip window sizing and keyboard helpers, and disable data cursors, respectively. |

All grid results contain `fig`, `axes`, `layout`, `pos`, `lines`, `line_grid`,
`legend` and `meta`. Integrated plots expose the same artist through
`lines[panel][source]` and `line_grid[row, col, source]`. Padded cells and
unavailable handles are `None`. Custom artists remain accessible on the axes.
`finish(fig_out)` updates the result in place. `finish(fig, axes)` also works.

Single-column comparisons split after six signals. Each result represents one
figure. For subsequent figures iterate over `fig_out.get("other_pages", [])`,
calling `finish(page)` on each if finishing was deferred. The existing
`return_all=True` lists remain available.

`savefig(fig_out, name)` uses the result's layout size. An explicit `figsize`
wins. Bare figures keep the original default size of (10, 16) cm.

## Manual Plotting

For custom plots with manually added lines, scatter plots, annotations, or mixed artist types, prefer `plotops.subplots()` followed by `plotops.finish()`:

```python
fig_out = plotops.subplots(
    2, 1,
    layout_kwargs={"subsize": (3.0, 8.0)},
    xlabel="Time [s]",
    ylabel=["Case A [N]", "Case B [N]"],
    ylog=False,
    grid=True,
)

fig = fig_out["fig"]
axes = fig_out["axes"]

axes[0, 0].plot(x1, y1)
axes[1, 0].scatter(x2, y2)

plotops.finish(fig_out, suptitle="Main title")
```

`plotops.finish()` is the recommended way to give custom subplot-based figures the same kind of post-plot behavior that high-level helpers already provide automatically, including axis tightening, figure-level legend placement, hiding unused padded axes, cursor hookup, and interactive figure helpers.

Use the explicit `layout()` + `subplot()` form when the layout dictionary must be inspected, reused for export, or shared across figures:

```python
layout = plotops.layout(2, 1)
axes, fig = plotops.subplot(2, 1, layout=layout)
```

For `plotops.subplot(...)` and `plotops.subplots(...)`, `ylabel` supports three explicit forms:

- a single string to apply to every axis
- a list of length `nrow` to apply one y-label per subplot row across all columns
- a list of length `nrow * ncol` to apply one y-label per axis in row-major order

For example, `ylabel=["MSD", ""]` on a `2 x 1` or `2 x 2` subplot grid labels the first row as `MSD` and leaves the second row unlabeled.

For `xlim` and `ylim`, pass `None` for automatic limits, one numeric `(min, max)` pair to broadcast it to every axis, or one pair per axis in row-major order. For `grid`, pass one boolean for all axes or one boolean per axis; enabled grid lines are drawn behind the plotted data.

`plotops.subplots()` returns a dictionary with `"fig"`, `"axes"`, `"pos"`, and `"layout"`. You may provide a previously computed layout with `fig_layout=layout`; do not provide both `fig_layout` and `layout_kwargs`.

## Choosing A Plotting API

| Plot type | Preferred API |
|---|---|
| Standard source comparison | `plotops.multiplot()` |
| Time domain plus FFT | `plotops.plot_timefreq()` |
| Matrix-style 3D input | `plotops.plot3d()` |
| Custom artists or mixed plot types | `plotops.subplots()` + `plotops.finish()` |
| Inspected, reused, or shared layout | `plotops.layout()` + `plotops.subplot()` + `plotops.finish()` |

For a standard comparison with one subplot per signal and one line per source, use `plotops.multiplot()`. Pass each source as a `(signals, samples)` array and supply per-source colors and line styles directly. Use a manual plotting loop only when the comparison requires behavior that `multiplot()` and its returned handles cannot provide.

## Closing Figures

`plotops.close()` closes all open matplotlib figures by default:

```python
plotops.close()
```

Pass a figure handle, number, or name to close only that target:

```python
plotops.close(fig_out["fig"])
```

## Time And Frequency

For repeated "time on the left, FFT on the right" plots, use `plot_timefreq()`:

```python
fig_layout = plotops.layout(1, 2)

fig_out = plotops.plot_timefreq(
    [x1, x2],
    [y1, y2],
    labels=["Case A", "Case B"],
    ylabel="Force [N]",
    freq_xlim=(0, 1),
    fig_layout=fig_layout,
)
```

This keeps the same legend/layout behavior as `plotxy()` while internally building one time row and one positive-frequency FFT row per signal. In practice, `plot_timefreq()` supports the common `plotxy()` options such as `labels`, `color`, `linestyle`, `linewidth`, `legend`, `layout_kwargs`, and `suptitle`, and adds time/frequency-specific arguments such as `time_xlabel`, `freq_xlabel`, `fft_ylabel`, `time_xlim`, `freq_xlim`, and `ylog_freq`.

## Existing legends with `finish()`

`finish()` keeps axis legends by default (`axis_legend="keep"`) for backward
compatibility. To replace them with only the shared legend above the active axes,
declare the complete desired content explicitly:

```python
# For the reproduction where the legend contains only plotted artists:
handles, labels = ax.get_legend_handles_labels()
plotops.finish(
    fig, axes,
    axis_legend="replace",
    legend_handles=handles,
    legend_labels=labels,
    cursor=False,
    interactive=False,
)
```

For custom/proxy entries, retain and pass the original handles and labels used
in `ax.legend(...)`, including any tuples, and supply custom handlers through
`legend_kwargs={"handler_map": ...}` when needed. Axis collection alone does not
recover proxy entries. Explicit content is authoritative: entries you omit will
not appear in the replacement. Replacement requires both lists when axis legends
exist and rejects empty content; it never assumes equivalence from label text.
Explicit entries with identical labels are retained.

Only legends on active axes are removed, after the shared legend is successfully
created. Repeated calls refresh the single legend owned by `finish()` for that
figure, preserving unrelated user-created figure legends. Pass the explicit
content again on subsequent calls to retain proxies. `legend=False` leaves all
existing legends untouched. `savefig()` preserves and styles both legend types;
its warning explains the replacement option and can be ignored when both types
are intentional.

## Examples

The example scripts live in [examples](examples):

- [example1.py](examples/example1.py): 2D plotting workflows
- [example2.py](examples/example2.py): surface and isoline plotting
- [example3.py](examples/example3.py): matrix-style subplot layouts
- [example4.py](examples/example4.py): 3D matrix plotting
- [example5.py](examples/example5.py) combines source comparisons with custom residuals

Example outputs:

<img src="examples/plot_example_1.png" width="500">
<img src="examples/plot_example_2.png" width="500">
<img src="examples/plot_example_3.png" width="1200">
<img src="examples/plot_example_4.png" width="1200">

