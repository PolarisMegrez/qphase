"""qphase_viz: Phase Plane Plotters
---------------------------------------------------------
Plotters for phase space correlations.

Public API
----------
``PhasePlanePlotter`` : Plots phase plane data (Im vs Re or Ch_j vs Ch_i).
"""

from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from qphase.core.dataset import DatasetResultProtocol
from qphase.data import DataKind

from ..config import PhasePlaneConfig, PhasePlaneSpec
from ..render import apply_axes_style, draw_annotations, save_figure, styled_figure
from ..styles import RenderOptions
from ..typed_input import require_single_scan_point, select_product, trajectory_array
from .base import PlotterProtocol


class PhasePlanePlotter(PlotterProtocol):
    """Plots phase plane data (Im vs Re or Ch_j vs Ch_i).

    Attributes
    ----------
    name : ClassVar[str]
        The name of the plotter ("phase_plane").
    description : ClassVar[str]
        A description of the plotter.
    config_schema : ClassVar[type[PhasePlaneConfig]]
        The configuration schema for this plotter.

    """

    name: ClassVar[str] = "phase_plane"
    description: ClassVar[str] = "Phase Plane Plotter"
    config_schema: ClassVar[type[PhasePlaneConfig]] = PhasePlaneConfig

    def __init__(self, config: PhasePlaneConfig | None = None, **kwargs: Any) -> None:
        """Initialize the PhasePlanePlotter.

        Parameters
        ----------
        config : PhasePlaneConfig | None, optional
            The configuration object.
        **kwargs : Any
            Keyword arguments to create a configuration if none is provided.

        """
        if config is None:
            config = PhasePlaneConfig(**kwargs)
        self.config = config

    def plot(
        self,
        data: DatasetResultProtocol,
        output_dir: Path,
        format: str,
        options: RenderOptions | None = None,
    ) -> list[Path]:
        """Generate phase plane plots from the provided data.

        Parameters
        ----------
        data : DatasetResultProtocol
            Typed bundle containing a trajectory product.
        output_dir : Path
            The directory to save the plots to.
        format : str
            The file format for the plots (e.g., "png", "pdf").
        options : RenderOptions | None
            Engine-resolved style; ``None`` renders with the publication
            defaults.

        Returns
        -------
        list[Path]
            A list of paths to the generated plot files.

        """
        base = options or RenderOptions()
        generated_files = []
        for spec in self.config.plots:
            generated_files.append(
                self._plot_single(data, spec, output_dir, format, base)
            )
        return generated_files

    def _plot_single(
        self,
        data: DatasetResultProtocol,
        spec: PhasePlaneSpec,
        output_dir: Path,
        format: str,
        base: RenderOptions,
    ) -> Path:
        """Generate a single phase plane plot.

        Parameters
        ----------
        data : DatasetResultProtocol
            Typed bundle containing a trajectory product.
        spec : PhasePlaneSpec
            The specification for the single plot.
        output_dir : Path
            The directory to save the plot to.
        format : str
            The file format for the plot.
        base : RenderOptions
            Engine-resolved style this figure layers its own overrides onto.

        Returns
        -------
        Path
            The path to the generated plot file.

        """
        product = select_product(
            data,
            role="trajectories",
            kind=DataKind.TIME_SERIES,
            quantity="field_amplitude",
            quantity_field="alpha",
            fields=("alpha",),
        )
        require_single_scan_point(data, product)
        values = trajectory_array(product)
        y = values.reshape(-1, values.shape[-2], values.shape[-1])

        ch_x = spec.channel_x
        ch_y = spec.channel_y

        # Flatten trajectories for phase plane statistics
        # (N*T, M)
        y_flat = y.reshape(-1, y.shape[-1])

        if ch_y is None:
            # Re vs Im of single channel
            x_data = np.real(y_flat[:, ch_x])
            y_data = np.imag(y_flat[:, ch_x])
            xlabel = f"Re(Ch{ch_x})"
            ylabel = f"Im(Ch{ch_x})"
        else:
            # Ch_y vs Ch_x (Real parts usually, or Abs? Let's assume Real for
            # now or just raw values if real)
            # If complex, phase plane usually implies Re/Im.
            # If comparing two modes, maybe |a|^2 vs |b|^2 or Re(a) vs Re(b)?
            # Let's assume we plot Real parts if complex, or values if real.
            # Or maybe we should stick to the standard "Phase Space" definition.
            # Let's use Real parts for general correlation.
            x_data = np.real(y_flat[:, ch_x])
            y_data = np.real(y_flat[:, ch_y])
            xlabel = f"Re(Ch{ch_x})"
            ylabel = f"Re(Ch{ch_y})"

        options = base.merged(
            style=spec.style,
            editable=spec.editable,
            overrides=spec.style_overrides,
        )

        with styled_figure(
            options,
            figsize=spec.figsize,
            dpi=spec.dpi,
            constrained_layout=spec.constrained_layout,
        ) as (fig, ax):
            mode = spec.mode

            if mode == "scatter":
                # Downsample if too many points for scatter
                max_points = 10000
                if len(x_data) > max_points:
                    idx = np.random.choice(len(x_data), max_points, replace=False)
                    x_plot = x_data[idx]
                    y_plot = y_data[idx]
                else:
                    x_plot = x_data
                    y_plot = y_data

                ax.scatter(x_plot, y_plot, alpha=0.1, s=1, c="k")

            elif mode == "hist2d":
                h = ax.hist2d(
                    x_data, y_data, bins=spec.bins, cmap=spec.cmap, density=True
                )
                fig.colorbar(h[3], ax=ax, label="Probability Density")

            elif mode == "kde":
                # Simple Gaussian KDE approximation or contour
                # For now, fallback to hist2d as KDE is expensive on large
                # datasets without scipy optimization or implement a simple
                # contour over hist2d
                counts, xedges, yedges = np.histogram2d(
                    x_data, y_data, bins=spec.bins, density=True
                )
                x_centers = (xedges[:-1] + xedges[1:]) / 2
                y_centers = (yedges[:-1] + yedges[1:]) / 2
                X, Y = np.meshgrid(x_centers, y_centers)

                # Smooth slightly?

                c = ax.contourf(X, Y, counts.T, cmap=spec.cmap, levels=20)
                fig.colorbar(c, ax=ax, label="Density")

            apply_axes_style(
                ax,
                title=spec.title,
                xlabel=spec.xlabel or xlabel,
                ylabel=spec.ylabel or ylabel,
                xlim=spec.xlim,
                ylim=spec.ylim,
                grid=spec.grid,
            )
            draw_annotations(ax, spec.annotations)
            return save_figure(
                fig, output_dir, spec.filename or f"phase_plane_{mode}", format
            )
