def set_plot_style(style='lsa'):
    import matplotlib.pyplot as plt
    import matplotlib as mpl

    # 通用风格
    base = {
        'font.family': 'sans-serif',
        'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
        'axes.edgecolor': 'black',
        'axes.labelcolor': 'black',
        'xtick.color': 'black',
        'ytick.color': 'black',
        'axes.formatter.use_mathtext': True,
        'figure.dpi': 150,
        'savefig.dpi': 600,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.02,
        'axes.facecolor': 'white',
        'figure.facecolor': 'white',
    }

    if style == 'lsa':
        params = {
            'font.size': 8,
            'axes.labelsize': 9,
            'axes.titlesize': 9,
            'legend.fontsize': 8,
            'legend.frameon': False,
            'lines.linewidth': 1.2,
            'lines.markersize': 4,
            'axes.grid': False,
            'figure.figsize': (3.54, 2.5),
            'image.cmap': 'viridis',
        }
    elif style == 'oe':
        params = {
            'font.size': 9,
            'axes.labelsize': 10,
            'axes.titlesize': 10,
            'legend.fontsize': 9,
            'legend.frameon': True,
            'lines.linewidth': 1.0,
            'axes.grid': True,
            'grid.alpha': 0.2,
            'grid.linestyle': '--',
            'figure.figsize': (3.5, 2.6),
            'image.cmap': 'plasma',
        }
    elif style == 'nature':
        params = {
            'font.size': 7,
            'axes.labelsize': 8,
            'axes.titlesize': 8,
            'legend.fontsize': 7,
            'legend.frameon': False,
            'lines.linewidth': 1.2,
            'axes.grid': False,
            'figure.figsize': (3.5, 2.3),
            'image.cmap': 'gray',
        }
    elif style == 'ieee':
        params = {
            'font.size': 10,
            'axes.labelsize': 10,
            'axes.titlesize': 10,
            'legend.fontsize': 9,
            'legend.frameon': True,
            'axes.grid': True,
            'grid.alpha': 0.5,
            'grid.linestyle': ':',
            'lines.linewidth': 1.5,
            'figure.figsize': (3.5, 2.6),
            'image.cmap': 'jet',
        }
    else:
        print(f"[Warning] Unknown style: {style}, fallback to 'lsa'")
        return set_plot_style('lsa')

    # 合并并应用
    base.update(params)
    mpl.rcParams.update(base)
