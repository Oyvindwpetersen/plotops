#%%

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import is_color_like
import matplotlib.ticker as mticker

from . import misc
from . import figure


#%%

def plotxy(
    x_list,
    y_list,
    *,
    labels=None,
    color=None,
    linestyle=('-',),
    linewidth=(0.8,),
    marker=(None,),
    alpha=(1.0,),
    xlabel=None,
    ylabel=None,
    suptitle='',
    xlog=False,
    ylog=False,
    xlim=None,
    ylim=None,
    grid=None,
    sharex=False,
    sharey=False,
    signal_axis=0,
    axes=None,
    finish=True,
    tight='auto',
    interactive=True,
    fig_layout=None,
    legend=True,
    cursor=True,
    ncols=None,
    layout_kwargs=None,
    legend_kwargs=None,
    return_all=False,
    **plot_kwargs
):
    """
    Plot multiple data sources row-wise.
    
    Parameters
    ----------
    x_list : array-like or list
        One shared 1D x-array per source, or one x-array per subplot row.
    y_list : array-like or list
        One 1D/2D y-array per source, or one y-array per subplot row.
    signal_axis : {0, 1}
        Use 1 for (samples, signals) sources.
    axes : Axes or array, optional
        Existing axes, one per signal in row-major order. A vector is a column.
    finish : bool
        Set False to add artists before calling plotops.finish(result).
    fig_layout, layout_kwargs : dict, optional
        Supply a computed layout or options for layout(), respectively.
    sharex, sharey : bool or 'row', 'col', 'all', 'none'
        Link limits and scales within each figure.
    labels : list of str, optional
    ncols : int, optional
    return_all : bool, optional
        If True, include all generated figures and axes groups in the output.
    
    Returns
    -------
    dict
        Figure, axes, lines, and metadata.
    """

    # -------------------------------------------------
    # helpers
    # -------------------------------------------------

    def _is_rowwise_x(x, nrow):
        if isinstance(x, np.ndarray):
            return x.ndim == 2 and x.shape[0] == nrow

        if isinstance(x, (str, bytes)) or not isinstance(x, (list, tuple)):
            return False

        if len(x) != nrow:
            return False

        return any(not np.isscalar(xi) for xi in x)

    def _is_rowwise_y(y):
        if isinstance(y, np.ndarray):
            return y.ndim == 2

        if isinstance(y, (str, bytes)) or not isinstance(y, (list, tuple)):
            return False

        return any(not np.isscalar(yi) for yi in y)

    def _normalize_y_source(y):
        if _is_rowwise_y(y):
            if isinstance(y, np.ndarray):
                return [_to_1d(yi) for yi in y]
            return [_to_1d(yi) for yi in list(y)]

        return [_to_1d(y)]

    def _normalize_x_source(x, y_rows, idx):
        if _is_rowwise_x(x, len(y_rows)):
            if isinstance(x, np.ndarray):
                x_rows = [_to_1d(xi) for xi in x]
            else:
                x_rows = [_to_1d(xi) for xi in list(x)]
        else:
            x_shared = _to_1d(x)
            x_rows = [x_shared] * len(y_rows)

        for i, (xi, yi) in enumerate(zip(x_rows, y_rows)):
            if yi.size != xi.size:
                raise ValueError(
                    f'idx {idx}, row {i}: x.size={xi.size}, y.size={yi.size}'
                )

        return x_rows

    if not isinstance(y_list, (list, tuple)):
        y_list = [y_list]
    
    y_list = _orient_sources(y_list, signal_axis)
    y_rows_list = [_normalize_y_source(y) for y in y_list]
    if not y_rows_list or not y_rows_list[0]:
        raise ValueError('Provide at least one source and signal')
    n_source = len(y_rows_list)
    
    # Handle missing x_list
    if x_list is None or (isinstance(x_list, (list, tuple)) and len(x_list) == 0):
        N = y_rows_list[0][0].size
        x_default = np.arange(1, N + 1)
        x_list = [x_default.copy() for _ in range(n_source)]
    
    # Now normalize x_list
    if not isinstance(x_list, (list, tuple)):
        x_list = [x_list]
    
    if len(x_list) == 1 and n_source > 1:
        x_list = x_list * n_source

    if len(x_list) != n_source:
        raise ValueError(
            f'x_list length ({len(x_list)}) does not match '
            f'y_list length ({n_source})'
        )

    n_signal = len(y_rows_list[0])
    x_rows_list = []

    rows = []
    errors = []

    for j, (x, y_rows) in enumerate(zip(x_list, y_rows_list)):
        if len(y_rows) != n_signal:
            errors.append(
                f'y_list[{j}]: rows={len(y_rows)} (expected {n_signal})'
            )
            first_size = y_rows[0].size if len(y_rows) > 0 else 0
            rows.append((j, '-', len(y_rows), first_size))
            continue

        try:
            x_rows = _normalize_x_source(x, y_rows, j)
        except ValueError as exc:
            errors.append(str(exc))
            x_rows = None

        if x_rows is not None:
            x_rows_list.append(x_rows)
            x_size_info = x_rows[0].size if all(xi.size == x_rows[0].size for xi in x_rows) else 'var'
            y_size_info = y_rows[0].size if all(yi.size == y_rows[0].size for yi in y_rows) else 'var'
        else:
            x_rows_list.append(None)
            x_size_info = 'err'
            y_size_info = 'err'

        rows.append((j, x_size_info, len(y_rows), y_size_info))

    if errors:
        header = ' idx (source) | x.size | y.rows | y.size '
        sep = '-' * len(header)
        table = '\n'.join(
            f'{j:4d} | {str(xs):>6s} | {yr:6d} | {str(yc):>6s}'
            for j, xs, yr, yc in rows
        )

        raise ValueError(
            'Input dimension check failed:\n'
            + '\n'.join(errors)
            + '\n\nOverview of all sources:\n'
            + header + '\n' + sep + '\n' + table
        )

    # -------------------------------------------------
    # defaults and broadcast styling
    # -------------------------------------------------

    if labels is None:
        labels = [str(j + 1) for j in range(n_source)]
    elif isinstance(labels, str):
        labels = [labels]
    if len(labels) != n_source:
        raise ValueError(f'Expected {n_source} source labels')

    if color is None:
        color = misc.color(n_source)
    elif is_color_like(color):
        color = [color] * n_source
    styles = {
        key: figure._to_n(value, n_source, key)
        for key, value in dict(color=color, linestyle=linestyle, linewidth=linewidth,
                               marker=marker, alpha=alpha).items()
    }

    if ncols is not None and (not isinstance(ncols, (int, np.integer)) or ncols < 1):
        raise ValueError('ncols must be a positive integer')
    target = None
    if axes is not None:
        if fig_layout is not None or layout_kwargs is not None:
            raise ValueError('Existing axes already have a layout')
        target = np.asarray(axes, dtype=object)
        if target.ndim > 2 or target.size != n_signal:
            raise ValueError(f'Expected one existing axis per signal ({n_signal})')
        if target.ndim < 2:
            target = target.reshape(-1, ncols or 1)
        if ncols is not None and target.shape[1] != ncols:
            raise ValueError('Existing grid does not match ncols')
        ncols = target.shape[1]
        if len(set(target.flat)) != n_signal or len({ax.figure for ax in target.flat}) != 1:
            raise ValueError('Provide distinct axes belonging to one figure')
    if ncols is None:
        ncols = 1

    if ylabel is None:
        ylabel = [f'$y_{i+1}$' if target is None else None for i in range(n_signal)]
    ylabel = figure._to_n(ylabel, n_signal, 'ylabel')
    xlogs = figure._to_n(xlog, n_signal, 'xlog')
    ylogs = figure._to_n(ylog, n_signal, 'ylog')
    xlimits = figure._to_n_with_limit_pair(xlim, n_signal, 'xlim', allow_none=True)
    ylimits = figure._to_n_with_limit_pair(ylim, n_signal, 'ylim', allow_none=True)
    if grid is None and target is None:
        grid = True
    grids = figure._to_n(grid, n_signal, 'grid')

    per_page = 6 if ncols == 1 and target is None else n_signal
    pages = []
    for start in range(0, n_signal, per_page):
        stop = min(start + per_page, n_signal)
        count = stop - start
        nrows = (count + ncols - 1) // ncols
        pad = nrows * ncols - count
        section = slice(start, stop)
        if target is None:
            page_xlabel = 'x' if xlabel is None else xlabel
            if isinstance(xlabel, (list, tuple)) and len(xlabel) == n_signal and n_signal != ncols:
                page_xlabel = list(xlabel[section]) + [None] * pad
            out = figure.subplots(
                nrows, ncols, fig_layout=fig_layout, layout_kwargs=layout_kwargs,
                xlabel=page_xlabel, ylabel=ylabel[section] + [None] * pad,
                xlog=xlogs[section] + [False] * pad, ylog=ylogs[section] + [False] * pad,
                xlim=xlimits[section] + [None] * pad, ylim=ylimits[section] + [None] * pad,
                grid=grids[section] + [False] * pad, sharex=sharex, sharey=sharey,
            )
        else:
            fig = target.flat[0].figure
            figure._share_axes(target, sharex, sharey)
            xlabels = [None] * count
            if xlabel is not None:
                if isinstance(xlabel, (list, tuple)) and len(xlabel) == count:
                    xlabels = list(xlabel)
                else:
                    xlabels[-ncols:] = figure._to_n(xlabel, ncols, 'xlabel')
            figure._style_subplot_axes(target.flat, xlabels, ylabel, xlogs, ylogs,
                                       xlimits, ylimits, grids)
            out = dict(fig=fig, axes=target, layout=getattr(fig, '_plotops_layout', None),
                       pos=[list(ax.get_position().bounds) for ax in target.flat], legend=None)

        line_grid = np.full((nrows, ncols, n_source), None, dtype=object)
        lines = []
        for local, i in enumerate(range(start, stop)):
            ax = out['axes'].flat[local]
            row = []
            for j in range(n_source):
                style = {key: values[j] for key, values in styles.items()}
                line, = ax.plot(x_rows_list[j][i], y_rows_list[j][i],
                                label=labels[j], **style, **plot_kwargs)
                row.append(line)
            line_grid[divmod(local, ncols)] = row
            lines.append(row)

        out.update(lines=lines, line_grid=line_grid, meta=dict(
            n_source=n_source, n_signal=n_signal, n_active=count, ncols=ncols,
            ylog=ylog, labels=labels, ylabel=ylabel, signal_axis=signal_axis,
        ))
        options = dict(legend=legend, legend_kwargs=legend_kwargs, tight=tight,
                       cursor=cursor, interactive=interactive, suptitle=suptitle)
        out['meta']['finish_kwargs'] = options
        if finish:
            figure.finish(out)
        pages.append(out)

    result = pages[0]
    if len(pages) > 1:
        result['other_pages'] = pages[1:]
    if return_all:
        result['figs'] = [page['fig'] for page in pages]
        result['axes_all'] = [page['axes'] for page in pages]
        result['lines_all'] = [page['lines'] for page in pages]
    return result


def plot_timefreq(
    t_list,
    y_list,
    *,
    labels=None,
    color=None,
    linestyle=('-',),
    linewidth=(0.8,),
    marker=(None,),
    alpha=(1.0,),
    signal_axis=0,
    time_xlabel='t [s]',
    freq_xlabel='f [Hz]',
    ylabel=None,
    fft_ylabel=None,
    suptitle='',
    ylog_freq=False,
    time_xlim=None,
    freq_xlim=None,
    legend=True,
    cursor=True,
    layout_kwargs=None,
    legend_kwargs=None,
    **plot_kwargs
):
    """
    Plot time series and one-sided FFT side-by-side for each signal row.

    Parameters
    ----------
    t_list : array-like or list of array-like
        Time vectors per source.
    y_list : array-like or list of array-like
        Signal matrices per source with shape (nsignal, npoints).
        One time vector is used per source and converted internally to
        row-wise time and frequency data before delegating to `plotxy()`.

    Returns
    -------
    dict
        Figure, axes, line handles, and metadata.
    """

    if not isinstance(y_list, (list, tuple)):
        y_list = [y_list]

    y_list = [_to_2d(y) for y in _orient_sources(y_list, signal_axis)]
    if not y_list or len({y.shape[0] for y in y_list}) != 1:
        raise ValueError('All time series sources must have the same signal count')
    n_source = len(y_list)

    if not isinstance(t_list, (list, tuple)):
        t_list = [t_list]
    if len(t_list) == 1 and n_source > 1:
        t_list = t_list * n_source

    t_list = [_to_1d(t) for t in t_list]

    if len(t_list) != n_source:
        raise ValueError(
            f't_list length ({len(t_list)}) does not match '
            f'y_list length ({n_source})'
        )

    n_signal = y_list[0].shape[0]

    if ylabel is None:
        ylabel = [f'$y_{i+1}$' for i in range(n_signal)]
    ylabel = figure._to_n(ylabel, n_signal, 'ylabel')

    if fft_ylabel is None:
        fft_ylabel = [f'|FFT({lab})|' for lab in ylabel]
    fft_ylabel = figure._to_n(fft_ylabel, n_signal, 'fft_ylabel')

    if color is None:
        color = misc.color(n_source)

    x_tf = []
    y_tf = []

    for t, y in zip(t_list, y_list):
        x_rows = []
        y_rows = []

        for i in range(n_signal):
            dt = np.mean(np.diff(t))
            freq = np.fft.rfftfreq(t.size, d=dt)
            amp = np.abs(np.fft.rfft(y[i, :]))

            x_rows.extend([t, freq])
            y_rows.extend([y[i, :], amp])

        x_tf.append(x_rows)
        y_tf.append(y_rows)

    ylabel_tf = [val for pair in zip(ylabel, fft_ylabel) for val in pair]
    ylog_tf = [val for log in figure._to_n(ylog_freq, n_signal, 'ylog_freq')
               for val in (False, log)]
    time_limits = figure._to_n_with_limit_pair(time_xlim, n_signal, 'time_xlim', allow_none=True)
    freq_limits = figure._to_n_with_limit_pair(freq_xlim, n_signal, 'freq_xlim', allow_none=True)
    xlim_tf = [val for pair in zip(time_limits, freq_limits) for val in pair]

    fig_out = plotxy(
        x_tf,
        y_tf,
        labels=labels,
        color=color,
        linestyle=linestyle,
        linewidth=linewidth,
        marker=marker,
        alpha=alpha,
        xlabel=[time_xlabel, freq_xlabel],
        ylabel=ylabel_tf,
        suptitle=suptitle,
        ylog=ylog_tf,
        xlim=xlim_tf,
        legend=legend,
        cursor=cursor,
        ncols=2,
        layout_kwargs=layout_kwargs,
        legend_kwargs=legend_kwargs,
        **plot_kwargs
    )

    fig_out['time_lines'] = fig_out['lines'][0::2]
    fig_out['freq_lines'] = fig_out['lines'][1::2]
    fig_out['meta']['signal_axis'] = signal_axis
    fig_out['meta']['fft_ylabel'] = fft_ylabel
    fig_out['meta']['ylog_freq'] = ylog_freq

    return fig_out


def _orient_sources(sources, signal_axis):
    if signal_axis == 0:
        return sources  # Includes ragged, row-wise data.
    if signal_axis != 1:
        raise ValueError('signal_axis must be 0 or 1')
    oriented = []
    for source in sources:
        y = np.asarray(source)
        if y.ndim not in (1, 2):
            raise ValueError('signal_axis=1 requires 1D or 2D source arrays')
        oriented.append(y.T)
    return oriented


def _to_1d(x):
    x = np.asarray(x)
    if x.ndim == 2 and 1 in x.shape:
        return x.reshape(-1)
    if x.ndim != 1:
        raise ValueError('x must be 1D or (1,N)/(N,1)')
    return x


def _to_2d(y):
    y = np.asarray(y)
    if y.ndim == 1:
        return y.reshape(1, -1)
    if y.ndim != 2:
        raise ValueError('y must be 1D or 2D')
    return y

#%%

def plot3d(x, y, **plotxy_kwargs):
    """
    Plot list of 3D matrices using 2D flattening.
    
    Parameters
    ----------
    x : array-like
    y : list of ndarray (n1, n2, n3)
    
    Returns
    -------
    dict
        Output from plotxy.
    """

    if plotxy_kwargs.pop('signal_axis', 0) != 0:
        raise ValueError('plot3d requires (rows, columns, samples) matrices')
    if isinstance(y, np.ndarray):
        y = [y]

    if not isinstance(y, (list, tuple)) or not y:
        raise ValueError('y must be a list (or tuple) of 3D arrays')

    y_list = []
    x_list = x

    grid_shape = None

    for yk in y:
        yk = np.asarray(yk)
        if yk.ndim != 3:
            raise ValueError('Each element of y must have shape (n1, n2, n3)')

        n1, n2, _ = yk.shape
        if grid_shape is not None and (n1, n2) != grid_shape:
            raise ValueError('All matrices must have the same row and column counts')
        grid_shape = (n1, n2)
        ncols = n2

        # Flatten this matrix row-by-row
        y2d = misc.matrix_3d_to_2d(yk)   # shape (n1*n2, n3)

        y_list.append(y2d)

    # Enforce matrix layout (number of columns = matrix columns)
    plotxy_kwargs.setdefault('ncols', ncols)
    
    if plotxy_kwargs.get('axes') is None:
        plotxy_kwargs.setdefault('ylabel', misc.labels_2d(n1, n2))
    

    return plotxy(x_list, y_list, **plotxy_kwargs)
    
#%%

from matplotlib.colors import LogNorm

def matrix_grid(
    M,
    xlabels=None,
    ylabels=None,
    ax=None,
    cmap='viridis',
    vmin=None,
    vmax=None,
    scale='linear',          # 'linear' or 'log'
    show_values=False,
    value_fmt='{:.2e}',
    colorbar=True,
    title='Matrix plot',
):
    """
    Plot a matrix as a colored grid.

    Parameters
    ----------
    M : ndarray, shape (ny, nx)
        Matrix to plot.
    xlabels : list of str, optional
        Tick labels for columns.
    ylabels : list of str, optional
        Tick labels for rows.
    ax : matplotlib Axes, optional
        Axes to plot into. If None, a new figure is created.
    cmap : str
        Colormap.
    vmin, vmax : float, optional
        Color scale limits.
    scale : {'linear', 'log'}
        Color scaling.
    show_values : bool
        If True, annotate each cell with its value.
    value_fmt : str
        Format string for annotations.
    colorbar : bool
        If True, show colorbar.
    title : str
        Figure title.
    """

    M = np.asarray(M)
    if M.ndim != 2:
        raise ValueError('M must be a 2D matrix')

    ny, nx = M.shape

    if xlabels is not None and len(xlabels) != nx:
        raise ValueError('xlabels must have length equal to number of columns')
    if ylabels is not None and len(ylabels) != ny:
        raise ValueError('ylabels must have length equal to number of rows')

    if ax is None:
        fig, ax = plt.subplots(figsize=(1.1 * nx, 1.1 * ny))
    else:
        fig = ax.figure

    if scale == 'log':
        if np.any(M <= 0):
            raise ValueError('Log scale requires strictly positive values')
        norm = LogNorm(vmin=vmin, vmax=vmax)
        im = ax.imshow(M, cmap=cmap, norm=norm)
    elif scale == 'linear':
        im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax)
    else:
        raise ValueError("scale must be 'linear' or 'log'")

    ax.set_xticks(np.arange(nx))
    ax.set_yticks(np.arange(ny))

    if xlabels is not None:
        ax.set_xticklabels(xlabels)
    if ylabels is not None:
        ax.set_yticklabels(ylabels)

    ax.tick_params(top=True, bottom=False, labeltop=True, labelbottom=False)
    ax.set_title(title, pad=20)

    # Grid lines
    ax.set_xticks(np.arange(-0.5, nx, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, ny, 1), minor=True)
    ax.grid(which='minor', color='k', linestyle='-', linewidth=0.3)
    ax.tick_params(which='minor', bottom=False, left=False)

    if show_values:
        for i in range(ny):
            for j in range(nx):
                val = M[i, j]
                ax.text(
                    j, i,
                    value_fmt.format(val),
                    ha='center',
                    va='center',
                    fontsize=8,
                    color='white' if im.norm(val) > 0.6 else 'black',
                )

    if colorbar:
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Value')

    ax.set_aspect('equal')
    fig.tight_layout()

    return ax


#%%

def corr(
    cov,
    labels=None,
    ax=None,
    cmap='coolwarm',
    vmin=-1.0,
    vmax=1.0,
    show_values=False,
    value_fmt='{:.2f}',
    colorbar=True,
    title='Correlation matrix',
):
    """
    Plot correlation matrix derived from a covariance matrix.

    Parameters
    ----------
    cov : ndarray, shape (n, n)
        Covariance matrix.
    labels : list of str, optional
        Axis labels. Defaults to ['x_1', ..., 'x_n'].
    ax : matplotlib Axes, optional
        Axes to plot into. If None, a new figure is created.
    cmap : str
        Colormap for correlation values.
    vmin, vmax : float
        Color scale limits (default [-1, 1]).
    show_values : bool
        If True, annotate each cell with its correlation value.
    value_fmt : str
        Format string for annotations.
    colorbar : bool
        If True, show colorbar.
    title : str
        Figure title.
    """

    cov = np.asarray(cov)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError('cov must be a square matrix')

    n = cov.shape[0]

    # Convert covariance → correlation
    std = np.sqrt(np.diag(cov))
    if np.any(std == 0):
        raise ValueError('Zero variance encountered in covariance matrix')

    corr = cov / np.outer(std, std)
    corr = np.clip(corr, -1.0, 1.0)

    # Labels
    if labels is None:
        labels = [f'$x_{{{i+1}}}$' for i in range(n)]
    if len(labels) != n:
        raise ValueError('labels must have length n')

    # Axes
    if ax is None:
        fig, ax = plt.subplots(figsize=(1.2 * n, 1.2 * n))
    else:
        fig = ax.figure

    im = ax.imshow(corr, cmap=cmap, vmin=vmin, vmax=vmax)

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)

    ax.tick_params(top=True, bottom=False, labeltop=True, labelbottom=False)
    ax.set_title(title, pad=20)

    # Grid for square layout
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which='minor', color='k', linestyle='-', linewidth=0.3)
    ax.tick_params(which='minor', bottom=False, left=False)

    # Annotations
    if show_values:
        for i in range(n):
            for j in range(n):
                ax.text(
                    j, i,
                    value_fmt.format(corr[i, j]),
                    ha='center',
                    va='center',
                    fontsize=9,
                    color='black' if abs(corr[i, j]) < 0.6 else 'white',
                )

    # Colorbar
    if colorbar:
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Correlation')

    ax.set_aspect('equal')
    fig.tight_layout()

    return corr, ax

#%%

from matplotlib.tri import Triangulation
from matplotlib.colors import LogNorm
from mpl_toolkits.mplot3d.art3d import Line3DCollection

def surfiso(x,f,*,
    xlabel='x',ylabel='y',zlabel='z',
    facealpha=0.8,
    displayname='',
    isolines=20,
    linestyle='-',
    linewidth=0.3,
    view=(40, 15),
    cbar=True,
    cbarlocation='right',
    xtick=None,
    ytick=None,
    xlpos=(0.0, 0.0, 0.0),
    xlog=False,
    ylog=False,
    zlog=False,
    markercolor=(0.5, 0.5, 0.5),
    markersize=None,
    cmap='GnBu'
):
    
    """
    Plot triangulated 3D surface with optional isolines.
    
    Parameters
    ----------
    x : ndarray, shape (N, 2)
        2D coordinates.
    f : ndarray, shape (N,)
        Scalar field values.
    xlabel, ylabel, zlabel : str
        Axis labels.
    facealpha : float
        Surface transparency.
    isolines : int or array-like
        Number or explicit levels.
    linestyle : str
        Line style for isolines.
    linewidth : float
        Isoline width.
    view : (float, float)
        (azimuth, elevation).
    xlog, ylog, zlog : bool
        Log scaling flags.
    cmap : str
        Colormap.
    
    Returns
    -------
    h_surf : Poly3DCollection
        Surface handle.
    h_iso : list
        List of Line3DCollection handles.
    """

    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2:
        raise ValueError('x must have shape (N, 2)')

    f = _as_1d(f)
    if x.shape[0] != f.shape[0]:
        raise ValueError('x and f must have equal number of rows')

    fig = plt.gcf()
    ax = plt.gca()
    if not hasattr(ax, 'zaxis'):
        fig.delaxes(ax)
        ax = fig.add_subplot(111, projection='3d')
    
    tri = Triangulation(x[:, 0], x[:, 1])
    z = f

    if zlog:
        if np.any(z <= 0):
            raise ValueError('zlog=True requires f > 0')
        norm = LogNorm(vmin=z.min(), vmax=z.max())
        h_surf = ax.plot_trisurf(tri, z, cmap=cmap, norm=norm,
                                 linewidth=0.0, alpha=facealpha)
    else:
        h_surf = ax.plot_trisurf(tri, z, cmap=cmap,
                                 linewidth=0.0, alpha=facealpha, shade=False)

    if displayname:
        h_surf.set_label(displayname)

    if xlog:
        ax.set_xscale('log')
    if ylog:
        ax.set_yscale('log')
    if zlog:
        ax.set_zscale('log')

    if zlog and np.isscalar(isolines):
        levels = np.logspace(np.log10(z.min()), np.log10(z.max()), int(isolines))
    else:
        levels = _iso_values_from_spec(z, isolines)

    segs_by_level = isoline_segments_on_triangulation(tri, z, levels)

    h_iso = []
    for _, segs in segs_by_level:
        if segs.size == 0:
            h_iso.append(None)
            continue
        lc = Line3DCollection(segs, linewidths=linewidth, linestyles=linestyle)
        lc.set_color(markercolor)
        ax.add_collection3d(lc)
        h_iso.append(lc)

    if markersize is not None:
        ax.plot(x[:, 0], x[:, 1], z, 'o',
                color=markercolor, markersize=markersize)

    ax.minorticks_off()
    if xtick is not None:
        ax.set_xticks(np.asarray(xtick, dtype=float))
    if ytick is not None:
        ax.set_yticks(np.asarray(ytick, dtype=float))

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_zlabel(zlabel)

    try:
        lab = ax.xaxis.get_label()
        lab.set_position((lab.get_position()[0] + xlpos[0],
                          lab.get_position()[1] + xlpos[1]))
    except Exception:
        pass

    ax.view_init(elev=view[1], azim=view[0])

    if cbar:
        cb = plt.colorbar(h_surf, ax=ax, location=cbarlocation)
        if zlog:
            ticks = cb.get_ticks()
            ticks = ticks[(ticks > 0) & np.isfinite(ticks)]
            if ticks.size:
                e = np.round(np.log10(ticks)).astype(int)
                cb.set_ticks(10.0 ** e)
                cb.set_ticklabels([rf'$10^{{{ei}}}$' for ei in e])

    ax.set_xlim(x[:, 0].min(), x[:, 0].max())
    ax.set_ylim(x[:, 1].min(), x[:, 1].max())
    dz = 0.05 * (z.max() - z.min()) if z.max() > z.min() else 1.0
    ax.set_zlim(z.min(), z.max() + dz)

    return h_surf, h_iso

def _as_1d(a):
    return np.asarray(a, dtype=float).ravel()


def _iso_values_from_spec(fvals, isolines):
    """
    MATLAB behavior:
      - scalar n: n equally spaced values strictly inside [min, max]
      - vector: use values directly
    """
    fmin = float(np.min(fvals))
    fmax = float(np.max(fvals))
    if np.isscalar(isolines):
        n = int(isolines)
        if n <= 0:
            return np.array([], dtype=float)
        return np.linspace(fmin, fmax, n + 2)[1:-1]
    return np.asarray(isolines, dtype=float).ravel()


def isoline_segments_on_triangulation(tri, f, levels):
    """
    Compute isoline segments on a triangulated surface.
    Returns list of (level, segments), segments shape (M, 2, 3).
    """
    x = tri.x
    y = tri.y
    triangles = tri.triangles
    f = _as_1d(f)

    if f.shape[0] != x.shape[0]:
        raise ValueError('f length must match number of vertices')

    p = np.column_stack([x, y, f])
    ftri = f[triangles]
    ptri = p[triangles]

    levels = np.asarray(levels, dtype=float).ravel()
    out = []

    def _interp(pa, pb, fa, fb, v):
        t = (v - fa) / (fb - fa)
        return pa + t[..., None] * (pb - pa)

    edges = [(0, 1), (1, 2), (2, 0)]

    for v in levels:
        g = ftri - v
        cross = []
        pts = []

        for a, b in edges:
            ga = g[:, a]
            gb = g[:, b]
            mask = (ga * gb) < 0.0
            cross.append(mask)

            pa = ptri[:, a, :]
            pb = ptri[:, b, :]
            fa = ftri[:, a]
            fb = ftri[:, b]

            pt = np.full((g.shape[0], 3), np.nan)
            ok = mask & (fb != fa)
            if np.any(ok):
                pt[ok] = _interp(pa[ok], pb[ok], fa[ok], fb[ok], v)
            pts.append(pt)

        cross = np.column_stack(cross)
        active = np.sum(cross, axis=1) == 2

        segs = []
        for ti in np.where(active)[0]:
            eids = np.where(cross[ti])[0]
            p0 = pts[eids[0]][ti]
            p1 = pts[eids[1]][ti]
            if np.all(np.isfinite(p0)) and np.all(np.isfinite(p1)):
                segs.append([p0, p1])

        out.append((v, np.asarray(segs)))

    return out


from .legacy import plotxy_old


