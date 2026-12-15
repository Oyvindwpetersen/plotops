#%%

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import tkinter as tk
import mplcursors
from PyQt5 import QtCore   # or PyQt6 / PySide2 depending on backend
import os
from numbers import Real


def close(target="all"):
    """Close Matplotlib figures.

    Parameters
    ----------
    target : ``"all"``, int, str, or matplotlib.figure.Figure, optional
        Figure target accepted by :func:`matplotlib.pyplot.close`. The default
        closes all open figures.
    """
    plt.close(target)


def _is_numeric_limit_pair(value):
    if isinstance(value, (str, bytes)) or value is None:
        return False

    if isinstance(value, np.ndarray):
        if value.ndim != 1 or value.size != 2:
            return False
        value = value.tolist()

    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return False

    return all(isinstance(v, Real) and not isinstance(v, (bool, np.bool_)) for v in value)


def _to_n_with_limit_pair(value, n, name, *, allow_none=False):
    if value is None:
        return [None] * n

    if _is_numeric_limit_pair(value):
        return [tuple(value)] * n

    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple, np.ndarray)):
        raise ValueError(
            f'{name} must be None, a numeric (min, max) pair, a one-element '
            f'sequence containing a pair, or a sequence of {n} pairs'
        )

    value = list(value)
    if len(value) == 1:
        if value[0] is None and allow_none:
            return [None] * n
        if not _is_numeric_limit_pair(value[0]):
            raise ValueError(
                f'{name} one-element sequence must contain a numeric (min, max) pair'
            )
        return [tuple(value[0])] * n
    if len(value) != n:
        raise ValueError(
            f'{name} length ({len(value)}) must be 1 or {n}; a numeric '
            f'two-element sequence is treated as one limit pair and broadcast'
        )

    normalized = []
    for i, item in enumerate(value):
        if item is None and allow_none:
            normalized.append(None)
        elif _is_numeric_limit_pair(item):
            normalized.append(tuple(item))
        else:
            raise ValueError(
                f'{name}[{i}] must be a numeric (min, max) pair'
                + (' or None' if allow_none else '')
            )
    return normalized


def _to_n(value, n, name, *, allow_none=False):
    if value is None and allow_none:
        return [None] * n

    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple, np.ndarray)):
        return [value] * n

    value = list(value)
    if len(value) == 1:
        return value * n
    if len(value) != n:
        raise ValueError(f'{name} length ({len(value)}) must be 1 or {n}')
    return value


def _normalize_subplot_ylabels(ylabel, nh, nw):
    n_axes = nh * nw

    if ylabel is None:
        return [None] * n_axes

    if isinstance(ylabel, (str, bytes)) or not isinstance(ylabel, (list, tuple, np.ndarray)):
        return [ylabel] * n_axes

    ylabel = list(ylabel)
    if len(ylabel) == 1:
        return ylabel * n_axes
    if len(ylabel) == nh:
        return [ylabel[ih] for ih in range(nh) for _ in range(nw)]
    if len(ylabel) == n_axes:
        return ylabel

    raise ValueError(
        f'ylabel length ({len(ylabel)}) must be 1, {nh} (number of rows), '
        f'or {n_axes} (number of axes)'
    )

#%%

def _subplot_figure(fig, layout):
    if fig is None:
        fig = plt.figure()
    if layout:
        fig._plotops_layout = layout
    if 'figsize' in layout:
        height, width = layout['figsize']
        fig.set_size_inches(width / 2.54, height / 2.54, forward=True)
    return fig


def subplot(nh, nw,
            layout=None,
            *,
            gap=0.05,
            marg_h=0.1,
            marg_w=0.05,
            weight_h=None,
            weight_w=None,
            fig=None,
            xlabel=None,
            ylabel=None,
            xlog=False,
            ylog=False,
            xlim=None,
            ylim=None,
            grid=True,
            sharex=False, sharey=False,
            return_pos=False,
            **kwargs):
    '''
    MATLAB-equivalent tight_subplot using absolute normalized gaps and margins.

    This version optionally accepts a layout dictionary returned from
    `figure.layout(...)`.

    Parameters
    ----------
    nh, nw : int
        Number of rows and columns.

    layout : dict, optional
        Dictionary returned by `layout(...)`. If provided,
        its normalized 'gap', 'marg_h', 'marg_w' values are used.

    xlabel, ylabel : str | list of str | None
        Axis labels to apply after subplot creation. `xlabel` is applied to the
        bottom row axes. `ylabel` supports scalar broadcast, one label per row,
        or one label per axis in row-major order.
    xlog, ylog : bool | list of bool
        Log scaling flags. Scalars are broadcast to all axes.
    xlim, ylim : tuple | list of tuple | None
        Optional axis limits. Scalars/tuples are broadcast to all axes.
    grid : bool | list of bool
        Grid visibility per axis. Scalars are broadcast to all axes. Enabled
        grid lines are drawn behind plotted data in black with alpha 0.15
        and linewidth 0.5 points.
    return_pos : bool, default False
        Include the normalized subplot rectangles as a third return value.

    Returns
    -------
    axes : ndarray of Axes, shape (nh, nw)
    fig  : matplotlib.figure.Figure
    pos  : list of [left, bottom, width, height], returned when return_pos=True
    '''

    # -------------------------------------------------
    # Unpack layout dict if provided
    # -------------------------------------------------
    if isinstance(layout, dict):
        gap = layout.get('gap', gap)
        marg_h = layout.get('marg_h', marg_h)
        marg_w = layout.get('marg_w', marg_w)

    # -------------------------------------------------
    # Normalize inputs (unchanged logic)
    # -------------------------------------------------
    import numpy as np
    fig = _subplot_figure(fig, layout if isinstance(layout, dict) else {})

    if np.isscalar(gap):
        gap = (gap, gap)
    if np.isscalar(marg_h):
        marg_h = (marg_h, marg_h)
    if np.isscalar(marg_w):
        marg_w = (marg_w, marg_w)

    if weight_h is None:
        weight_h = np.ones(nh)
    if weight_w is None:
        weight_w = np.ones(nw)

    weight_h = np.asarray(weight_h, dtype=float)
    weight_w = np.asarray(weight_w, dtype=float)

    weight_h /= weight_h.sum()
    weight_w /= weight_w.sum()

    H = 1.0 - sum(marg_h) - gap[0] * (nh - 1)
    W = 1.0 - sum(marg_w) - gap[1] * (nw - 1)

    if H <= 0 or W <= 0:
        raise ValueError('Margins and gaps leave no space for axes')

    axh = H * weight_h
    axw = W * weight_w

    axes_flat = []
    pos = []

    y = 1.0 - marg_h[1]
    for ih in range(nh):
        y -= axh[ih]
        x = marg_w[0]

        for iw in range(nw):
            p = [x, y, axw[iw], axh[ih]]
            pos.append(p)

            axes_flat.append(fig.add_axes(p))

            x += axw[iw] + gap[1]

        y -= gap[0]

    n_axes = len(axes_flat)
    ylabel_list = _normalize_subplot_ylabels(ylabel, nh, nw)

    if xlabel is None:
        xlabel_list = [None] * n_axes
    else:
        if isinstance(xlabel, (list, tuple)) and not isinstance(xlabel, (str, bytes)):
            xlabel_values = list(xlabel)
            if len(xlabel_values) == nw:
                xlabel_list = [None] * n_axes
                for idx, ax in enumerate(axes_flat):
                    row = idx // nw
                    col = idx % nw
                    if row == nh - 1:
                        xlabel_list[idx] = xlabel_values[col]
            else:
                xlabel_list = _to_n(xlabel, n_axes, 'xlabel')
        else:
            xlabel_list = [None] * n_axes
            for idx in range(n_axes):
                if idx // nw == nh - 1:
                    xlabel_list[idx] = xlabel

    axes = np.asarray(axes_flat, dtype=object).reshape(nh, nw)
    _share_axes(axes, sharex, sharey)
    _style_subplot_axes(axes_flat, xlabel_list, ylabel_list, xlog, ylog, xlim, ylim, grid)
    if return_pos:
        return axes, fig, pos
    return axes, fig


def _share_axes(axes, sharex, sharey):
    """Link limits and scales without changing tick label visibility."""
    for dim, mode in (('x', sharex), ('y', sharey)):
        if mode in (False, 'none'):
            continue
        if mode not in (True, 'all', 'row', 'col'):
            raise ValueError(f"share{dim} must be boolean, 'all', 'none', 'row' or 'col'")
        groups = {}
        for (row, col), ax in np.ndenumerate(axes):
            key = row if mode == 'row' else col if mode == 'col' else 0
            first = groups.setdefault(key, ax)
            if ax is first:
                continue
            siblings = getattr(ax, f'get_shared_{dim}_axes')()
            if not siblings.joined(ax, first):
                getattr(ax, f'share{dim}')(first)


def _style_subplot_axes(axes_flat, xlabel_list, ylabel_list, xlog, ylog, xlim, ylim, grid):
    n_axes = len(axes_flat)
    xlog_list = _to_n(xlog, n_axes, 'xlog')
    ylog_list = _to_n(ylog, n_axes, 'ylog')
    xlim_list = _to_n_with_limit_pair(xlim, n_axes, 'xlim', allow_none=True)
    ylim_list = _to_n_with_limit_pair(ylim, n_axes, 'ylim', allow_none=True)
    grid_list = _to_n(grid, n_axes, 'grid')
    for idx, ax in enumerate(axes_flat):
        if xlog_list[idx]:
            ax.set_xscale('log')
        if ylog_list[idx]:
            ax.set_yscale('log')
        if xlabel_list[idx] is not None:
            ax.set_xlabel(xlabel_list[idx])
        if ylabel_list[idx] is not None:
            ax.set_ylabel(ylabel_list[idx])
        if xlim_list[idx] is not None:
            ax.set_xlim(xlim_list[idx])
        if ylim_list[idx] is not None:
            ax.set_ylim(ylim_list[idx])
        if grid_list[idx] is not None:
            ax.set_axisbelow(True)
            ax.tick_params(axis='both', grid_color='black', grid_alpha=0.15,
                           grid_linewidth=0.5)
            ax.grid(bool(grid_list[idx]))


def _mosaic_edges(count, weights, extent, gap, spans):
    """Guide positions from the leading margin, including a trailing gap."""
    weights = np.ones(count) if weights is None else np.asarray(weights, dtype=float)
    if weights.shape != (count,) or not np.all(np.isfinite(weights) & (weights > 0)):
        raise ValueError(f'Expected {count} positive finite guide weights')
    # Full-width (or full-height) cuts separate independently sized bands.
    cuts = np.ones(count + 1, dtype=bool)
    for start, stop in spans:
        cuts[start + 1:stop] = False
    # Keep explicit weight changes proportional after subtracting gutters,
    # including where a panel in another row or column spans the cut.
    cuts[1:-1] |= weights[:-1] != weights[1:]
    boundaries = np.flatnonzero(cuts)
    available = extent - gap * (len(boundaries) - 2)
    if not np.isfinite(available) or available <= 0 or gap < 0:
        raise ValueError('Invalid gap or insufficient space inside margins')
    cumulative = np.r_[0., np.cumsum(weights)]
    edges = np.empty(count + 1)
    offset = 0.
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        band_weight = cumulative[stop] - cumulative[start]
        band_size = available * band_weight / cumulative[-1]
        # Including one trailing gap makes equal spans equal in size, even
        # when neighboring columns break at different guide rows.
        fraction = (cumulative[start:stop + 1] - cumulative[start]) / band_weight
        edges[start:stop + 1] = offset + fraction * (band_size + gap)
        offset = edges[stop]
    return edges


def subplot_mosaic(mosaic, layout=None, *, gap=0.05, marg_h=0.1, marg_w=0.05,
                   weight_h=None, weight_w=None, fig=None, xlabel=None, ylabel=None,
                   xlog=False, ylog=False, xlim=None, ylim=None, grid=True,
                   return_pos=False):
    """Create one axes per named rectangle in a 2-D mosaic ('.' is empty).

    Rows run top to bottom. Weights apply to guide rows and columns. Gap
    (vertical, horizontal), marg_h (bottom, top), and marg_w (left, right)
    use figure fractions. A plotops.layout dictionary overrides these
    values and supplies the figure size in centimeters.

    Return (axes_by_name, fig), optionally followed by a dictionary of
    normalized [left, bottom, width, height] rectangles. Per-panel settings
    follow first appearance in row-major order. A scalar xlabel labels
    panels touching the bottom edge.
    """
    if isinstance(mosaic, (str, bytes)):
        raise ValueError('Expected a rectangular 2-D mosaic')
    rows = list(mosaic)
    if not rows or any(isinstance(row, (str, bytes)) for row in rows):
        raise ValueError('Expected a nonempty rectangular 2-D mosaic')
    rows = [list(row) for row in rows]
    nh, nw = len(rows), len(rows[0])
    if not nw or any(len(row) != nw for row in rows):
        raise ValueError('Expected a nonempty rectangular 2-D mosaic')
    cells = {}
    for i, row in enumerate(rows):
        for j, name in enumerate(row):
            if name != '.':
                cells.setdefault(name, []).append((i, j))

    bounds = {}
    for name, points in cells.items():
        ii, jj = zip(*points)
        top, bottom = min(ii), max(ii) + 1
        left, right = min(jj), max(jj) + 1
        if len(points) != (bottom - top) * (right - left):
            raise ValueError(f'Panel {name!r} must fill a single rectangle')
        bounds[name] = (top, bottom, left, right)

    layout = {} if layout is None else layout
    gh, gw = _as_pair(layout.get('gap', gap))
    mb, mt = _as_pair(layout.get('marg_h', marg_h))
    ml, mr = _as_pair(layout.get('marg_w', marg_w))
    y = _mosaic_edges(nh, weight_h, 1 - mb - mt, gh,
                      ((t, b) for t, b, l, r in bounds.values()))
    x = _mosaic_edges(nw, weight_w, 1 - ml - mr, gw,
                      ((l, r) for t, b, l, r in bounds.values()))
    pos = {}
    for name, (top, bottom, left, right) in bounds.items():
        width = x[right] - x[left] - gw
        height = y[bottom] - y[top] - gh
        if min(width, height) <= 0:
            raise ValueError(f'Margins and gaps leave no space for panel {name!r}')
        pos[name] = [ml + x[left], 1 - mt - y[bottom] + gh, width, height]

    fig = _subplot_figure(fig, layout)
    axes = {name: fig.add_axes(rect) for name, rect in pos.items()}
    if isinstance(xlabel, (list, tuple, np.ndarray)):
        xlabels = _to_n(xlabel, len(axes), 'xlabel')
    else:
        xlabels = [xlabel if bottom == nh else None for _, bottom, _, _ in bounds.values()]
    _style_subplot_axes(axes.values(), xlabels, _to_n(ylabel, len(axes), 'ylabel'),
                        xlog, ylog, xlim, ylim, grid)
    if return_pos:
        return axes, fig, pos
    return axes, fig


def subplots(
    nrow,
    ncol,
    *,
    fig_layout=None,
    layout_kwargs=None,
    **subplot_kwargs
):
    """
    Create a standard plotops subplot figure in one setup call.

    This is a convenience wrapper for the common custom-plotting setup:

    1. call `layout(nrow, ncol, **layout_kwargs)` to compute reproducible
       figure size, margins, and subplot spacing, unless `fig_layout` is
       supplied directly
    2. call `subplot(nrow, ncol, layout=fig_layout, **subplot_kwargs)` to
       create the matplotlib figure and axes
    3. return one dictionary containing the figure, axes, positions, and layout

    The wrapper does not draw data and does not call `finish(...)`. Custom
    plotting code should draw on `out["axes"]` and then call `finish(...)`
    explicitly when the figure is ready.

    Parameters
    ----------
    nrow, ncol : int
        Number of subplot rows and columns.
    fig_layout : dict, optional
        Existing layout dictionary returned from `layout(...)`. If omitted,
        this function computes one with `layout(nrow, ncol, **layout_kwargs)`.
    layout_kwargs : dict, optional
        Keyword arguments forwarded to `layout(...)` when `fig_layout` is not
        supplied.
    **subplot_kwargs
        Keyword arguments forwarded to `subplot(...)`, such as `xlabel`,
        `ylabel`, `xlog`, `ylog`, `xlim`, `ylim`, `grid`, `weight_h`,
        `weight_w`, or `fig`.

    Returns
    -------
    dict
        Dictionary with:

        - `"fig"`: matplotlib figure handle
        - `"axes"`: 2D NumPy object array of axes, shape `(nrow, ncol)`
        - `"pos"`: list of normalized axes positions
        - `"layout"`: layout dictionary used to create the figure
    """

    if fig_layout is not None and layout_kwargs is not None:
        raise ValueError('Provide either fig_layout or layout_kwargs, not both')

    if fig_layout is None:
        # Older high-level calls passed the result of layout() here.
        if layout_kwargs and 'subsize_cm' in layout_kwargs:
            fig_layout = layout_kwargs
        else:
            fig_layout = layout(nrow, ncol, **dict(layout_kwargs or {}))

    axes, fig, pos = subplot(
        nrow,
        ncol,
        layout=fig_layout,
        return_pos=True,
        **subplot_kwargs
    )

    return {
        'fig': fig,
        'axes': axes,
        'pos': pos,
        'layout': fig_layout,
        'lines': None,
        'line_grid': None,
        'legend': None,
        'meta': {},
    }


def finish(
    fig,
    axes=None,
    *,
    legend=None,
    legend_handles=None,
    legend_labels=None,
    legend_kwargs=None,
    axis_legend='keep',
    tight=None,
    xlim=None,
    ylim=None,
    ylog=None,
    hide_unused=True,
    n_active=None,
    suptitle=None,
    cursor=None,
    interactive=None,
):
    """
    Apply standard post-plot finishing for custom subplot workflows.

    Parameters
    ----------
    fig : Figure or plotops result dictionary
        Pass a result directly to update its legend and active axes in place.
    axes : array-like of Axes, optional
        Required with a bare figure.
    legend : bool
        Add or replace the figure-level legend owned by finish(). False
        leaves all existing legends untouched. Other figure legends are preserved.
    legend_handles, legend_labels : list, optional
        Explicit legend content. If omitted, handles/labels are collected
        from the axes and deduplicated by label.
    legend_kwargs : dict, optional
        Forwarded to `fig.legend(...)`.
    axis_legend : {'keep', 'replace'}
        Keep existing axis legends by default (backward compatible). 'replace'
        removes legends on active axes only after creating the shared legend.
        When axis legends exist, replacement requires both legend_handles and
        legend_labels, declaring the complete desired content, including proxies
        and custom entries. Rendered legend handles cannot reliably recover the
        originals; matching label text does not establish equivalence. Pass any
        custom handlers through legend_kwargs['handler_map']. Empty replacement
        content is rejected. Ignored when legend=False.
    tight : 'auto' or bool
        By default tighten only automatic dimensions. True forces both
        dimensions to autoscale, False skips tightening.
    xlim, ylim : pair or sequence of pairs, optional
        Override limits per active axis, even when tightening is disabled.
    ylog : bool or sequence, optional
        Override log padding detection for visible-range line fitting.
    hide_unused : bool
        Hide padded axes after `n_active`.
    n_active : int, optional
        Number of active axes. Defaults to all axes.
    suptitle : str, optional
        Figure super-title.
    cursor : bool
        Enable `mplcursors` on active axes.
    interactive : bool
        Enable figure window sizing and keyboard helpers.

    Returns
    -------
    dict
        Metadata and created artists.
    """

    if isinstance(fig, dict):
        if axes is not None:
            raise ValueError('Pass a result alone or a figure and axes')
        out = fig
        fig, axes = out['fig'], out['axes']
        if n_active is None:
            n_active = out['meta'].get('n_active')
    else:
        if axes is None:
            raise ValueError('axes are required with a figure')
        out = dict(fig=fig, layout=getattr(fig, '_plotops_layout', None),
                   lines=None, line_grid=None, meta={})
    options = out['meta'].get('finish_kwargs', {})
    if tight is None:
        tight = options.get('tight', 'auto')
    if legend is None:
        legend = options.get('legend', True)
    if interactive is None:
        interactive = options.get('interactive', True)
    if cursor is None:
        cursor = options.get('cursor', True)
    if legend_kwargs is None:
        legend_kwargs = options.get('legend_kwargs')
    if suptitle is None:
        suptitle = options.get('suptitle')
    if tight not in ('auto', True, False):
        raise ValueError("tight must be 'auto', True or False")

    axes_arr = np.asarray(axes, dtype=object)
    axes_flat = axes_arr.reshape(-1).tolist()

    if len(axes_flat) == 0:
        raise ValueError('axes must contain at least one axis')

    if n_active is None:
        n_active = len(axes_flat)

    n_active = int(n_active)
    if n_active < 0 or n_active > len(axes_flat):
        raise ValueError('n_active must be between 0 and number of axes')

    active_axes = axes_flat[:n_active]
    inactive_axes = axes_flat[n_active:]

    axis_legends = []
    if legend:
        if axis_legend not in ('keep', 'replace'):
            raise ValueError("axis_legend must be 'keep' or 'replace'")
        if axis_legend == 'replace':
            from matplotlib.legend import Legend
            axis_legends = [child for ax in active_axes
                            for child in ax.get_children()
                            if isinstance(child, Legend)]
            if axis_legends and (legend_handles is None or legend_labels is None):
                raise ValueError(
                    "axis_legend='replace' requires explicit legend_handles and "
                    "legend_labels containing all desired entries, including "
                    "custom/proxy entries; use axis_legend='keep' to retain both."
                )
            if axis_legends and len(legend_handles) == 0:
                raise ValueError('Cannot replace axis legends with empty legend content')

    def _set_visible_y_limits(ax, frac, ylog_axis=False):
        xlim_current = ax.get_xlim()
        xlo, xhi = sorted(xlim_current)
        ymins = []
        ymaxs = []

        for line in ax.lines:
            if not line.get_visible() or line.get_transform() != ax.transData:
                continue

            xdata = np.asarray(line.get_xdata(orig=False))
            ydata = np.asarray(line.get_ydata(orig=False))

            if xdata.size == 0 or ydata.size == 0:
                continue

            mask = np.isfinite(xdata) & np.isfinite(ydata)
            mask &= (xdata >= xlo) & (xdata <= xhi)

            if ylog_axis:
                mask &= ydata > 0

            if not np.any(mask):
                continue

            y_visible = ydata[mask]
            ymins.append(np.min(y_visible))
            ymaxs.append(np.max(y_visible))

        if not ymins:
            return

        ymin = min(ymins)
        ymax = max(ymaxs)

        if ymin == ymax:
            delta = 0.05 * abs(ymin) if ymin != 0 else 1.0
            ymin -= delta
            ymax += delta
            if ylog_axis and ymin <= 0:
                ymin = min(y for y in [min(ymins), ymax / 10] if y > 0)

        ylim = _expand_limits((ymin, ymax), frac, log=ylog_axis)
        ax.set_ylim(ylim[::-1] if ax.yaxis_inverted() else ylim)
        ax._plotops_auto_ylim = ax.get_ylim()

    def _collect_legend_entries(ax_list):
        collected = []
        seen = set()

        for ax in ax_list:
            handles_i, labels_i = ax.get_legend_handles_labels()
            for h, label in zip(handles_i, labels_i):
                if not label or label.startswith('_'):
                    continue
                if label in seen:
                    continue
                seen.add(label)
                collected.append((h, label))

        return collected

    def _rowwise_order(n_items, ncol):
        nrow = int(np.ceil(n_items / ncol))
        order = []
        for c in range(ncol):
            for r in range(nrow):
                idx = r * ncol + c
                if idx < n_items:
                    order.append(idx)
        return order

    ylog_list = _to_n(ylog, n_active, 'ylog')
    xlimits = _to_n_with_limit_pair(xlim, n_active, 'xlim', allow_none=True)
    ylimits = _to_n_with_limit_pair(ylim, n_active, 'ylim', allow_none=True)

    # Apply group limits before fitting any member of a shared group.
    if tight is True:
        for ax in active_axes:
            ax.set_autoscalex_on(True)
            ax.set_autoscaley_on(True)
    for ax, xl, yl in zip(active_axes, xlimits, ylimits):
        if xl is not None:
            ax.set_xlim(xl)
        if yl is not None:
            ax.set_ylim(yl)
            ax._plotops_auto_ylim = None

    if tight:
        for ax, log in zip(active_axes, ylog_list):
            if ax.get_autoscalex_on():
                ax.margins(x=0)
            if getattr(ax, '_plotops_auto_ylim', None) == ax.get_ylim():
                ax.set_autoscaley_on(True)
            ax._plotops_auto_ylim = None
            if ax.get_autoscaley_on():
                ax.margins(y=0.05)
                # Matplotlib computes the union for shared axes and mixed artists.
                if (not ax.get_autoscalex_on() and ax.lines and not ax.collections
                        and not ax.patches and not ax.images
                        and len(ax.get_shared_y_axes().get_siblings(ax)) == 1):
                    _set_visible_y_limits(ax, 0.05, ax.get_yscale() == 'log' if log is None else log)

    if cursor:
        for ax in active_axes:
            previous_cursor = getattr(ax, '_plotops_cursor', None)
            if previous_cursor is not None:
                previous_cursor.remove()
            ax._plotops_cursor = mplcursors.cursor(ax, hover=False)

    if hide_unused:
        for ax in inactive_axes:
            ax.set_visible(False)

    if suptitle not in (None, ''):
        fig.suptitle(suptitle, fontweight='bold', fontsize=10)

    legend_artist = None
    if legend and n_active > 0:
        legend_kwargs = dict(legend_kwargs or {})

        if legend_handles is None or legend_labels is None:
            entries = _collect_legend_entries(active_axes)
            if legend_handles is None:
                legend_handles = [h for h, _ in entries]
            if legend_labels is None:
                legend_labels = [label for _, label in entries]

        if len(legend_handles) != len(legend_labels):
            raise ValueError('legend_handles and legend_labels must have same length')

        if len(legend_handles) > 0:
            ncol = legend_kwargs.pop('ncols', legend_kwargs.pop('ncol', min(len(legend_handles), 5)))
            if ncol < 1:
                raise ValueError('Legend column count must be positive')
            order = _rowwise_order(len(legend_handles), ncol)
            legend_handles = [legend_handles[i] for i in order]
            legend_labels = [legend_labels[i] for i in order]

            right_edge = max(ax.get_position().x1 for ax in active_axes)
            top_edge = max(ax.get_position().y1 for ax in active_axes)
            vertical_gap = legend_kwargs.pop('vertical_gap', 0.02)

            defaults = dict(
                loc='lower right',
                bbox_to_anchor=(right_edge, top_edge + vertical_gap),
                bbox_transform=fig.transFigure,
                ncol=ncol,
                columnspacing=1.0,
                handlelength=1.5,
                handletextpad=0.5,
                borderaxespad=0,
                frameon=True,
            )
            if 'loc' in legend_kwargs:
                # A custom location should be relative to the whole figure.
                defaults.pop('bbox_to_anchor')
            defaults.update(legend_kwargs)
            legend_artist = fig.legend(legend_handles, legend_labels, **defaults)
            if axis_legends and len(legend_artist.get_texts()) != len(legend_labels):
                legend_artist.remove()
                raise ValueError(
                    'Replacement legend omitted entries; provide supported handles '
                    "and any required legend_kwargs['handler_map']. Existing "
                    'legends were preserved.'
                )

        # Only remove our previous legend after successful construction. Never
        # infer ownership from content, labels, or placement.
        previous = getattr(fig, '_plotops_finish_legend', None)
        if previous is not None and previous in fig.legends:
            previous.remove()
        fig._plotops_finish_legend = legend_artist
        if legend_artist is not None:
            for axis_artist in axis_legends:
                axis_artist.remove()

    if interactive and not getattr(fig, '_plotops_interactive', False):
        size(fig)
        log_toggle(fig, key='l')
        enable_popout(fig, key='p')
        fig._plotops_interactive = True

    if 'pos' not in out:
        out['pos'] = [list(ax.get_position().bounds) for ax in axes_flat]
    out.update(axes=axes_arr, active_axes=active_axes,
               legend=getattr(fig, '_plotops_finish_legend', None))
    return out


def subplot_old(nh, nw,
                  gap=0.05,
                  marg_h=0.1,
                  marg_w=0.05,
                  weight_h=None,
                  weight_w=None,
                  fig=None,
                  **kwargs):
    """
    MATLAB-equivalent tight_subplot using absolute normalized gaps and margins.

    Parameters
    ----------
    nh, nw : int
        Number of rows and columns.
    gap : float or (float, float)
        Absolute gap size in normalized figure units (gap_h, gap_w).
    marg_h : float or (float, float)
        Absolute margins (bottom, top) in normalized units.
    marg_w : float or (float, float)
        Absolute margins (left, right) in normalized units.
    weight_h : array-like, optional
        Relative row heights (length nh).
    weight_w : array-like, optional
        Relative column widths (length nw).
    fig : matplotlib.figure.Figure, optional
        Figure to use (created if None).
    Returns
    -------
    axes : list of Axes
        Axes handles (row-wise, top-left first).
    pos : list of list
        [left, bottom, width, height] for each axes.
    """

    # --- normalize inputs ---
    if fig is None:
        fig = plt.figure()

    if np.isscalar(gap):
        gap = (gap, gap)
    if np.isscalar(marg_h):
        marg_h = (marg_h, marg_h)
    if np.isscalar(marg_w):
        marg_w = (marg_w, marg_w)

    if weight_h is None:
        weight_h = np.ones(nh)
    if weight_w is None:
        weight_w = np.ones(nw)

    weight_h = np.asarray(weight_h, dtype=float)
    weight_w = np.asarray(weight_w, dtype=float)

    if len(weight_h) != nh:
        raise ValueError('weight_h must have length nh')
    if len(weight_w) != nw:
        raise ValueError('weight_w must have length nw')

    weight_h /= weight_h.sum()
    weight_w /= weight_w.sum()

    # --- available space ---
    H = 1.0 - sum(marg_h) - gap[0] * (nh - 1)
    W = 1.0 - sum(marg_w) - gap[1] * (nw - 1)

    if H <= 0 or W <= 0:
        raise ValueError('Margins and gaps leave no space for axes')

    axh = H * weight_h
    axw = W * weight_w

    axes = []
    pos = []

    # --- build axes (top-left first) ---
    y = 1.0 - marg_h[1]
    for ih in range(nh):
        y -= axh[ih]
        x = marg_w[0]

        for iw in range(nw):
            p = [x, y, axw[iw], axh[ih]]
            pos.append(p)

            axes.append(fig.add_axes(p))

            x += axw[iw] + gap[1]

        y -= gap[0]

    return axes, fig, pos 


#%%

def layout(
    nrow,
    ncol,
    *,
    subsize=(3.0, 6.0),
    figsize=None,
    gap=(1.5, 2.0),
    marg_h=(1.2, 1.0),
    marg_w=(2, 0.8),
    latex=None,
    aspect=None
):
    """
    Compute figure and subplot sizing in cm, and a normalized tight-layout dict.

    Modes
    -----
    Mode A (subsize-driven):
        Provide `subsize` and leave `figsize=None`.
    Mode B (figure-driven):
        Provide `figsize` and leave `subsize=None`.

    Parameters
    ----------
    nrow, ncol : int
        Number of subplot rows and columns.
    subsize : None | (float, float)
        (h_ax, w_ax) size of ONE subplot in cm.
    figsize : None | (float, float)
        (h_fig, w_fig) of the full figure in cm.
    gap : float | (float, float)
        Inter-subplot gaps in cm: (gap_h, gap_w).
    marg_h : float | (float, float)
        Figure margins in cm: (bottom, top).
    marg_w : float | (float, float)
        Figure margins in cm: (left, right).
    latex : None | str | dict
        Optional LaTeX sizing preset (width/height overrides).
    aspect : None | float
        Only used in subplot-driven mode when `latex` sets width but not height.
        Enforces: height = width / aspect (aspect = W/H).

    Returns
    -------
    out : dict
        Dictionary with both absolute (cm) and normalized (0..1) layout:

        - 'figsize'    : (h_fig_cm, w_fig_cm)
        - 'subsize_cm' : (h_ax_cm, w_ax_cm)
        - 'gap_cm'     : (gap_h_cm, gap_w_cm)
        - 'marg_h_cm'  : (bottom_cm, top_cm)
        - 'marg_w_cm'  : (left_cm, right_cm)
        - 'gap'        : [gap_h_norm, gap_w_norm]
        - 'marg_h'     : [bottom_norm, top_norm]
        - 'marg_w'     : [left_norm, right_norm]

    Raises
    ------
    ValueError
        If inputs are inconsistent or margins/gaps leave no space.
    """

    if int(nrow) != nrow or int(ncol) != ncol or nrow <= 0 or ncol <= 0:
        raise ValueError('nrow and ncol must be positive integers')
    nrow = int(nrow)
    ncol = int(ncol)

    if subsize is None and figsize is None:
        raise ValueError('Provide subsize or figsize')

    # If both are given -> figsize takes precedence (keeps your original behavior)
    if subsize is not None and figsize is not None:
        subsize = None

    gap_h, gap_w = _as_pair(gap)
    mh0, mh1 = _as_pair(marg_h)
    mw0, mw1 = _as_pair(marg_w)

    # ------------------------------------------------------------
    # Parse latex option into target width/height overrides
    # ------------------------------------------------------------
    target_w = None
    target_h = None

    if latex is not None:
        if isinstance(latex, str):
            target_w = _latex_figwidth_cm(latex)
        elif isinstance(latex, dict):
            if 'width' in latex:
                target_w = float(latex['width'])
            if 'height' in latex:
                target_h = float(latex['height'])
        else:
            raise ValueError('latex must be None, a string preset, or a dict')

        if target_w is not None and target_w <= 0:
            raise ValueError('latex width must be positive')
        if target_h is not None and target_h <= 0:
            raise ValueError('latex height must be positive')

    # ------------------------------------------------------------
    # Mode A: subplot-driven
    # ------------------------------------------------------------
    if subsize is not None:
        h_ax, w_ax = _as_pair(subsize)
        if h_ax <= 0 or w_ax <= 0:
            raise ValueError('subsize must be positive')

        if target_w is not None:
            usable_w = target_w - mw0 - mw1 - (ncol - 1) * gap_w
            if usable_w <= 0:
                raise ValueError('Margins/gaps too large for requested latex width')
            w_ax = usable_w / ncol
            w_fig = target_w
        else:
            w_fig = ncol * w_ax + (ncol - 1) * gap_w + mw0 + mw1

        if target_h is not None:
            h_fig = target_h
            usable_h = h_fig - mh0 - mh1 - (nrow - 1) * gap_h
            if usable_h <= 0:
                raise ValueError('Margins/gaps too large for requested latex height')
            h_ax = usable_h / nrow
        elif (target_w is not None) and (aspect is not None):
            aspect = float(aspect)
            if aspect <= 0:
                raise ValueError('aspect must be positive')
            h_fig = w_fig / aspect
            usable_h = h_fig - mh0 - mh1 - (nrow - 1) * gap_h
            if usable_h <= 0:
                raise ValueError('Margins/gaps too large for aspect-implied height')
            h_ax = usable_h / nrow
        else:
            h_fig = nrow * h_ax + (nrow - 1) * gap_h + mh0 + mh1

    # ------------------------------------------------------------
    # Mode B: figure-driven
    # ------------------------------------------------------------
    else:
        h_fig, w_fig = _as_pair(figsize)  # NOTE: (h, w)
        if h_fig <= 0 or w_fig <= 0:
            raise ValueError('figsize must be positive')

        if target_w is not None:
            w_fig = target_w
        if target_h is not None:
            h_fig = target_h

        usable_h = h_fig - mh0 - mh1 - (nrow - 1) * gap_h
        usable_w = w_fig - mw0 - mw1 - (ncol - 1) * gap_w
        if usable_h <= 0 or usable_w <= 0:
            raise ValueError('Margins and gaps leave no space for axes')

        h_ax = usable_h / nrow
        w_ax = usable_w / ncol

    if h_fig <= 0 or w_fig <= 0:
        raise ValueError('Computed figure size is not positive')

    # ------------------------------------------------------------
    # Compute normalized tight layout values (merged from _dict_tight_from_cm)
    # ------------------------------------------------------------
    if min(gap_h, gap_w, mh0, mh1, mw0, mw1) < 0:
        raise ValueError('gap/margins must be non-negative')

    fig_layout = {
        # absolute (cm)
        'figsize': (h_fig, w_fig),
        'subsize_cm': (h_ax, w_ax),
        'gap_cm': (gap_h, gap_w),
        'marg_h_cm': (mh0, mh1),
        'marg_w_cm': (mw0, mw1),

        # normalized (0..1), compatible with figure.subplot(...)
        'gap':    [gap_h / h_fig, gap_w / w_fig],
        'marg_h': [mh0 / h_fig,   mh1 / h_fig],
        'marg_w': [mw0 / w_fig,   mw1 / w_fig],
    }

    return fig_layout



def layout_old(
    nrow,
    ncol,
    *,
    subsize=(3.0, 6.0),
    figsize=None,
    gap=(1.5, 2.0),
    marg_h=(1.2, 1.0),
    marg_w=(1.5, 0.8),
    latex=None,
    aspect=None
):
    '''
    Compute figure size (cm), subsize size (cm), and a normalized tight-layout
    dictionary compatible with your `subsize(...)` function (gap/margins in
    normalized figure units).

    This merges the two workflows:

    Mode A (subsize-driven)
    -----------------------
    Provide `subsize` and leave `figsize=None`:
      - Computes figure size from subsize size + gaps + margins.
      - If `latex` is provided, it overrides the figure width and adapts subsize width.
        Height can be controlled by `aspect` or by specifying latex height.

    Mode B (figure-driven)
    ----------------------
    Provide `figsize` and leave `subsize=None`:
      - Computes subsize size from figure size + gaps + margins.
      - If `latex` is provided, it can override the figure width (and optionally height).

    Parameters
    ----------
    nrow, ncol : int
        Number of subplot rows and columns.
    subsize : None | (float, float)
        (h_ax, w_ax) size of ONE subplot in cm. If provided, `figsize` must be None.
    figsize : None | (float, float)
        (h_fig, w_fig) of the full figure in cm. If provided, `subsize` must be None.
    gap : float | (float, float)
        Inter-subplot gaps in cm: (gap_h, gap_w).
    marg_h : float | (float, float)
        Figure margins in cm: (bottom, top).
    marg_w : float | (float, float)
        Figure margins in cm: (left, right).
    latex : None | str | dict
        Optional LaTeX sizing preset.

        If str: one of 'single', 'double', 'beamer' (common widths in cm).
          - In subplot-driven mode: overrides figure width; subplot width adapts.
          - In figure-driven mode: overrides figure width; height kept from fig.

        If dict:
          - Must include 'width' to override width, and may include 'height' to override height.
          - In subplot-driven mode: sets target width, optionally target height.
          - In figure-driven mode: overrides width and/or height.

    aspect : None | float
        Only used in subplot-driven mode when `latex` sets the width but not the height.
        Enforces: height = width / aspect  (aspect = W/H).
        Example: aspect=1.6.

    Returns
    -------
    figsize_out : (float, float)
        (h_fig, w_fig) of the figure.
    dict_tight : dict
        Normalized tight layout dictionary:
          {'gap':[gap_h_norm, gap_w_norm], 'marg_h':[bottom_norm, top_norm], 'marg_w':[left_norm, right_norm]}
    subsize_out : (float, float)
        (h_ax, w_ax) resulting subplot size in cm.

    Raises
    ------
    ValueError
        If both `subsize` and `figsize` are provided, or both are None,
        or if margins/gaps leave no space.
    '''
    if int(nrow) != nrow or int(ncol) != ncol or nrow <= 0 or ncol <= 0:
        raise ValueError('nrow and ncol must be positive integers')
    nrow = int(nrow)
    ncol = int(ncol)

    if subsize is None and figsize is None:
        raise ValueError('Provide subsize or figsize')

    # If both are given -> figsize takes precedence
    if subsize is not None and figsize is not None:
        subsize = None

    gap_h, gap_w = _as_pair(gap)
    mh0, mh1 = _as_pair(marg_h)
    mw0, mw1 = _as_pair(marg_w)

    # ------------------------------------------------------------
    # Parse latex option into target width/height overrides
    # ------------------------------------------------------------
    target_w = None
    target_h = None

    if latex is not None:
        if isinstance(latex, str):
            target_w = _latex_figwidth_cm(latex)
        elif isinstance(latex, dict):
            if 'width' in latex:
                target_w = float(latex['width'])
            if 'height' in latex:
                target_h = float(latex['height'])
        else:
            raise ValueError('latex must be None, a string preset, or a dict')

        if target_w is not None and target_w <= 0:
            raise ValueError('latex width must be positive')
        if target_h is not None and target_h <= 0:
            raise ValueError('latex height must be positive')

    # ------------------------------------------------------------
    # Mode A: subplot-driven
    # ------------------------------------------------------------
    if subsize is not None:
        h_ax, w_ax = _as_pair(subsize)
        if h_ax <= 0 or w_ax <= 0:
            raise ValueError('subsize must be positive')

        if target_w is not None:
            usable_w = target_w - mw0 - mw1 - (ncol - 1) * gap_w
            if usable_w <= 0:
                raise ValueError('Margins/gaps too large for requested latex width')
            w_ax = usable_w / ncol
            w_fig = target_w
        else:
            w_fig = ncol * w_ax + (ncol - 1) * gap_w + mw0 + mw1

        # Height strategy in subplot-driven mode:
        if target_h is not None:
            h_fig = target_h
            usable_h = h_fig - mh0 - mh1 - (nrow - 1) * gap_h
            if usable_h <= 0:
                raise ValueError('Margins/gaps too large for requested latex height')
            h_ax = usable_h / nrow
        elif (target_w is not None) and (aspect is not None):
            aspect = float(aspect)
            if aspect <= 0:
                raise ValueError('aspect must be positive')
            h_fig = w_fig / aspect
            usable_h = h_fig - mh0 - mh1 - (nrow - 1) * gap_h
            if usable_h <= 0:
                raise ValueError('Margins/gaps too large for aspect-implied height')
            h_ax = usable_h / nrow
        else:
            h_fig = nrow * h_ax + (nrow - 1) * gap_h + mh0 + mh1

    # ------------------------------------------------------------
    # Mode B: figure-driven
    # ------------------------------------------------------------
    else:
        h_fig, w_fig = _as_pair(figsize)  # NOTE: (h, w)
        if h_fig <= 0 or w_fig <= 0:
            raise ValueError('figsize must be positive')

        if target_w is not None:
            w_fig = target_w
        if target_h is not None:
            h_fig = target_h

        usable_h = h_fig - mh0 - mh1 - (nrow - 1) * gap_h
        usable_w = w_fig - mw0 - mw1 - (ncol - 1) * gap_w
        if usable_h <= 0 or usable_w <= 0:
            raise ValueError('Margins and gaps leave no space for axes')

        h_ax = usable_h / nrow
        w_ax = usable_w / ncol

    if h_fig <= 0 or w_fig <= 0:
        raise ValueError('Computed figure size is not positive')

    dict_tight = _dict_tight_from_cm(
        (h_fig, w_fig),
        gap_cm=gap,
        marg_h_cm=marg_h,
        marg_w_cm=marg_w
    )

    figsize_out = (h_fig, w_fig)
    subsize_out = (h_ax, w_ax)

    return figsize_out, dict_tight, subsize_out


def latex_preset_defaults(preset='single'):
    '''
    Convenience defaults (cm) for gaps and margins that usually work well with LaTeX sizing.

    Parameters
    ----------
    preset : str
        'single' | 'double' | 'beamer'

    Returns
    -------
    defaults : dict
        Dictionary with:
        - 'fig_width_cm'
        - 'gap_cm'    : (gap_h_cm, gap_w_cm)
        - 'marg_h_cm' : (bottom_cm, top_cm)
        - 'marg_w_cm' : (left_cm, right_cm)
    '''
    fig_width_cm = _latex_figwidth_cm(preset)

    if str(preset).lower() in ('double', 'twocol', 'two-col', '2col', '2-col'):
        gap_cm = (0.6, 0.6)
        marg_h_cm = (1.2, 0.9)
        marg_w_cm = (1.1, 0.7)
    elif str(preset).lower() in ('beamer', 'slide'):
        gap_cm = (0.7, 0.7)
        marg_h_cm = (1.0, 0.8)
        marg_w_cm = (1.0, 0.8)
    else:  # single
        gap_cm = (0.5, 0.5)
        marg_h_cm = (1.1, 0.9)
        marg_w_cm = (1.0, 0.7)

    return {
        'fig_width_cm': fig_width_cm,
        'gap_cm': gap_cm,
        'marg_h_cm': marg_h_cm,
        'marg_w_cm': marg_w_cm,
    }


def _as_pair(x):
    '''
    Normalize a scalar or a 2-tuple to a 2-tuple.

    Parameters
    ----------
    x : float | int | (float, float)
        If scalar, returned as (x, x). If iterable, must have length 2.

    Returns
    -------
    pair : (float, float)
        Two-element tuple.
    '''
    if isinstance(x, (int, float)):
        return (float(x), float(x))
    x = tuple(x)
    if len(x) != 2:
        raise ValueError('Expected scalar or length-2 iterable')
    return (float(x[0]), float(x[1]))


def _latex_figwidth_cm(preset='single'):
    '''
    Return common LaTeX figure widths in cm (de facto standards).
    '''
    preset = str(preset).lower()
    if preset in ('single', 'half', 'onecol', 'one-col', '1col', '1-col'):
        return 8.6
    if preset in ('double', 'twocol', 'two-col', '2col', '2-col'):
        return 17.8
    if preset in ('beamer', 'slide'):
        return 12.8
    raise ValueError("Unknown preset. Use 'single', 'double', 'half', or 'beamer'.")


def _dict_tight_from_cm(
    fig_cm,
    gap_cm,
    marg_h_cm,
    marg_w_cm
):
    '''
    Convert absolute gaps/margins in cm to normalized (0..1) values.

    Parameters
    ----------
    fig_cm : (float, float)
        (h_fig_cm, w_fig_cm) of the full figure.
    gap_cm : float | (float, float)
        (gap_h_cm, gap_w_cm)
    marg_h_cm : float | (float, float)
        (bottom_cm, top_cm).
    marg_w_cm : float | (float, float)
        (left_cm, right_cm).
    '''
    h_cm, w_cm = _as_pair(fig_cm)  # NOTE: (h, w)
    gap_h, gap_w = _as_pair(gap_cm)
    mh0, mh1 = _as_pair(marg_h_cm)
    mw0, mw1 = _as_pair(marg_w_cm)

    if h_cm <= 0 or w_cm <= 0:
        raise ValueError('fig_cm must be positive')
    if min(gap_h, gap_w, mh0, mh1, mw0, mw1) < 0:
        raise ValueError('gap/margins must be non-negative')

    return {
        'gap':    [gap_h / h_cm, gap_w / w_cm],
        'marg_h': [mh0 / h_cm,   mh1 / h_cm],
        'marg_w': [mw0 / w_cm,   mw1 / w_cm],
    }

#%%

def syncx(axes):
    """
    Share x-axes across multiple matplotlib Axes.

    Parameters
    ----------
    axes : list of matplotlib.axes.Axes
        List of axes. The first axis is used as reference.
        All subsequent axes will share its x-axis.

    Notes
    -----
    Zooming or panning in one axis updates all linked axes.
    """
    
    if not axes:
        return

    base = axes[0]
    for ax in axes[1:]:
        ax.sharex(base)

#%%

def axistight(ax, p=0.05, axes=('y',)):
    """
    Expand axis limits with relative padding (MATLAB-like behavior).

    Parameters
    ----------
    ax : matplotlib.axes.Axes or iterable of Axes
        Axis (or list of axes) to modify.
    p : float or sequence of float
        Relative padding fraction of data range.
    axes : iterable of str
        Axis specification strings:
        'x', 'y', '+x', '-y', 'x0', 'ylog', etc.

        Prefix '+' or '-' expands only one side.
        Suffix '0' forces lower bound to zero.
        Suffix 'log' applies padding in log10 space.
    """


    # --- allow ax to be a list/tuple ---
    if isinstance(ax, (list, tuple)):
        for a in ax:
            axistight(a, p=p, axes=axes)
        return

    # --- from here: ax is a single Axes ---
    ax.autoscale(enable=True, tight=True)

    if np.isscalar(p):
        p = [p] * len(axes)

    for frac, spec in zip(p, axes):
        log = spec.endswith('log')
        base = spec[:-3] if log else spec          # remove trailing 'log'
        axis = base[-1]                           # now 'x' or 'y'
    
        side = 'both'
        keep_zero = False
    
        if base.startswith('+'):
            side = 'positive'
        elif base.startswith('-'):
            side = 'negative'
        elif base.endswith('0'):
            keep_zero = True
    
        if axis == 'x':
            lim = ax.get_xlim()
            ax.set_xlim(_expand_limits(lim, frac, side, log, keep_zero))
        elif axis == 'y':
            lim = ax.get_ylim()
            ax.set_ylim(_expand_limits(lim, frac, side, log, keep_zero))

        
def _expand_limits(lim, frac, side='both', log=False, keep_zero=False):
    """
    Expand axis limits by a fraction of the data range.

    Parameters
    ----------
    lim : (low, high)
    frac : float
        Relative padding (e.g. 0.05)
    side : {'both', 'positive', 'negative'}
    log : bool
        Operate in log10 space
    keep_zero : bool
        Force lower limit to zero
    """
    lo, hi = lim

    if log:
        lo, hi = np.log10([lo, hi])

    rng = hi - lo
    if rng <= 0:
        return lim

    dlo = frac * rng if side in ('both', 'negative') else 0.0
    dhi = frac * rng if side in ('both', 'positive') else 0.0

    lo -= dlo
    hi += dhi

    if log:
        lo, hi = 10**lo, 10**hi

    if keep_zero:
        lo = 0.0

    return lo, hi

#%%

def tile(nw, nh, side=None, gap_px=10, extra_vgap_px=50,
         edge_px=20, top_gap_px=60, bottom_gap_px=100):
    """
    Tile all open matplotlib figure windows on the screen.

    Parameters
    ----------
    nw : int
        Number of columns of windows.
    nh : int
        Number of rows of windows.
    side : {'l', 'r', None}, optional
        Restrict tiling to left or right half of screen.
    gap_px : int
        Horizontal gap between windows (pixels).
    extra_vgap_px : int
        Additional vertical gap (pixels).
    edge_px : int
        Screen margin on left/right edges.
    top_gap_px : int
        Margin at top of screen.
    bottom_gap_px : int
        Margin at bottom of screen.

    Raises
    ------
    ValueError
        If screen size is insufficient.
    """


    figs = [plt.figure(n) for n in plt.get_fignums()]
    if not figs:
        print('No open figures to tile.')
        return

    # --- get screen size ---
    root = tk.Tk()
    root.withdraw()
    screen_w = root.winfo_screenwidth()
    screen_h = root.winfo_screenheight()
    root.destroy()

    # --- usable screen region ---
    x0 = edge_px
    y0 = top_gap_px
    usable_w = screen_w - 2 * edge_px
    usable_h = screen_h - top_gap_px - bottom_gap_px

    # --- left / right half ---
    if side == 'l':
        usable_w //= 2
    elif side == 'r':
        x0 += usable_w // 2
        usable_w //= 2

    # --- effective vertical gap ---
    vgap = gap_px + extra_vgap_px

    # --- window size ---
    win_w = (usable_w - (nw - 1) * gap_px) // nw
    win_h = (usable_h - (nh - 1) * vgap) // nh

    if win_w <= 0 or win_h <= 0:
        raise ValueError('Screen too small for requested layout.')

    backend = matplotlib.get_backend().lower()

    # --- tile figures ---
    for k, fig in enumerate(figs):
        row = k // nw
        col = k % nw
        if row >= nh:
            break

        x = x0 + col * (win_w + gap_px)
        y = y0 + row * (win_h + vgap)

        mgr = fig.canvas.manager
        fig.set_size_inches(win_w / fig.dpi, win_h / fig.dpi, forward=True)

        # --- TkAgg ---
        if 'tk' in backend:
            mgr.window.wm_geometry(f'{win_w}x{win_h}+{x}+{y}')

        # --- QtAgg ---
        elif 'qt' in backend:
            mgr.window.setGeometry(x, y, win_w, win_h)
            
            _bring_to_front(fig)
                        
        else:
            print(f'Backend {backend} does not support window tiling.')
            
        
def _bring_to_front(fig):
    mgr = fig.canvas.manager
    win = mgr.window

    try:
        # Make sure window is shown
        #win.show()

        # Temporarily toggle "always on top"
        win.setWindowState(
            win.windowState() & ~QtCore.Qt.WindowMinimized
        )
        win.raise_()
        win.activateWindow()

        win.setWindowFlag(QtCore.Qt.WindowStaysOnTopHint, True)
        win.show()
        win.setWindowFlag(QtCore.Qt.WindowStaysOnTopHint, False)
        win.show()

    except Exception as e:
        print('Could not raise window:', e)
  
#%%
  
def size(fig, width_frac=0.5, height_frac=0.5, y_center_frac=2/3):
    """
    Resize and position a matplotlib figure window.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to resize.
    width_frac : float
        Fraction of screen width.
    height_frac : float
        Fraction of screen height.
    y_center_frac : float
        Vertical center position measured from bottom
        (fraction of screen height).
    """

    
    root = tk.Tk()
    root.withdraw()
    screen_w = root.winfo_screenwidth()
    screen_h = root.winfo_screenheight()
    root.destroy()

    win_w = int(screen_w * width_frac)
    win_h = int(screen_h * height_frac)

    x = int((screen_w - win_w) / 2)
    y = int(screen_h * (1 - y_center_frac) - win_h / 2)

    mgr = fig.canvas.manager
    fig.set_size_inches(win_w / fig.dpi, win_h / fig.dpi, forward=True)

    backend = matplotlib.get_backend().lower()

    if 'tk' in backend:
        mgr.window.wm_geometry(f'{win_w}x{win_h}+{x}+{y}')
    elif 'qt' in backend:
        mgr.window.setGeometry(x, y, win_w, win_h)
    
    _bring_to_front(fig)
    
#%%

def enable_log_toggle_old(fig, key='l'):
    
    def on_key(event):
        if event.key != key:
            return

        ax = fig.gca()   # <- THIS is the fix

        if ax.get_yscale() == 'linear':
            ax.set_yscale('log')
        else:
            ax.set_yscale('linear')

        ax.relim()
        ax.autoscale_view()
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect('key_press_event', on_key)


#%%

def log_toggle(fig, key='l'):
    """
    Enable interactive toggling of y-axis between linear and log scale.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Target figure.
    key : str
        Keyboard key used to toggle scale.

    Notes
    -----
    Log scaling is applied only if all y-data are positive.
    """

    def on_key(event):
        if event.key != key:
            return

        ax = fig.gca()   # must be fig, not plt

        if ax.get_yscale() == 'linear':
            for line in ax.lines:
                y = line.get_ydata()
                if np.any(y <= 0):
                    print('Log not valid')
                    return
            ax.set_yscale('log')
        else:
            ax.set_yscale('linear')

        ax.relim()
        ax.autoscale_view()
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect('key_press_event', on_key)

    
#%%
    
def enable_active_axes_tracking(fig):
    state = {'ax': None}

    def on_click(event):
        if event.inaxes is not None:
            state['ax'] = event.inaxes

    fig.canvas.mpl_connect('button_press_event', on_click)
    return state

def popout_active_axes(fig, state):
    ax = state.get('ax', None)
    if ax is None:
        return

    import matplotlib.pyplot as plt

    new_fig, new_ax = plt.subplots()

    for line in ax.lines:
        new_ax.plot(
            line.get_xdata(),
            line.get_ydata(),
            label=line.get_label(),
            linestyle=line.get_linestyle(),
            linewidth=line.get_linewidth(),
            color=line.get_color(),
            marker=line.get_marker(),
        )

    new_ax.set_xlim(ax.get_xlim())
    new_ax.set_ylim(ax.get_ylim())
    new_ax.set_xscale(ax.get_xscale())
    new_ax.set_yscale(ax.get_yscale())

    new_ax.set_xlabel(ax.get_xlabel())
    new_ax.set_ylabel(ax.get_ylabel())
    new_ax.set_title(ax.get_title())

    new_ax.grid(True)

    if ax.get_legend() is not None:
        new_ax.legend()

    new_fig.tight_layout()

    try:
        size(new_fig)
    except Exception:
        pass

    try:
        _bring_to_front(new_fig)
    except Exception:
        pass

    new_fig.canvas.draw_idle()
    return new_fig, new_ax

def enable_popout(fig, key='p'):
    """
    Enable pop-out of active axes into new figure.

    Parameters
    ----------
    fig : Figure
    key : str
        Keyboard trigger.
    """
    state = enable_active_axes_tracking(fig)

    def on_key(event):
        if event.key != key:
            return
        popout_active_axes(fig, state)

    fig.canvas.mpl_connect('key_press_event', on_key)

#%%

from .legacy import enable_log_toggle_old, layout_old, subplot_old
