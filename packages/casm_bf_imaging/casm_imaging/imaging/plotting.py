"""
Plotting functions for CASM beamformer images.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from pathlib import Path


def plot_beamformer_image(
    image: np.ndarray,
    daz_deg: np.ndarray,
    dalt_deg: np.ndarray,
    source_name: str,
    output_path: str | Path | None = None,
    title: str | None = None,
    cmap: str = "hot",
    log_scale: bool = False,
    mark_center: bool = True,
    mark_peak: bool = True,
    figsize: tuple = (10, 8),
    vmin: float | None = None,
    vmax: float | None = None,
    close: bool = True,
):
    """
    Plot beamformer image with proper axis labels.

    Args:
        image: Beamformer image, shape (npix_alt, npix_az)
        daz_deg: Azimuth offset axis in degrees
        dalt_deg: Altitude offset axis in degrees
        source_name: Name of the source (for title)
        output_path: Path to save the figure
        title: Custom title (overrides default)
        cmap: Colormap name
        log_scale: Use logarithmic color scale
        mark_center: Mark the center (0, 0) with a crosshair
        mark_peak: Mark the peak location
        figsize: Figure size
        vmin, vmax: Color scale limits
        output_path: If given, save PNG to this path. If None, no save.
        close: If True, close the figure after saving. Set False when
            you want the figure to render inline in Jupyter.

    Returns:
        matplotlib Figure (always returned). When ``output_path`` is
        None and ``close`` is False, the figure stays live for inline
        rendering or further customization.
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Extent: [left, right, bottom, top] = [az_min, az_max, alt_min, alt_max]
    extent = [daz_deg[0], daz_deg[-1], dalt_deg[0], dalt_deg[-1]]

    # Set up normalization
    if log_scale:
        # Avoid log(0)
        img_plot = np.where(image > 0, image, np.min(image[image > 0]) / 10)
        if vmin is None:
            vmin = np.percentile(img_plot, 1)
        if vmax is None:
            vmax = np.max(img_plot)
        norm = LogNorm(vmin=vmin, vmax=vmax)
        im = ax.imshow(
            img_plot,
            origin="lower",
            extent=extent,
            aspect="equal",
            cmap=cmap,
            norm=norm,
        )
    else:
        im = ax.imshow(
            image,
            origin="lower",
            extent=extent,
            aspect="equal",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )

    # Mark center
    if mark_center:
        ax.axhline(0, color="white", linestyle="--", linewidth=0.5, alpha=0.7)
        ax.axvline(0, color="white", linestyle="--", linewidth=0.5, alpha=0.7)
        ax.plot(0, 0, "w+", markersize=15, markeredgewidth=2, alpha=0.8)

    # Mark peak
    if mark_peak:
        peak_idx = np.unravel_index(np.argmax(image), image.shape)
        peak_alt = dalt_deg[peak_idx[0]]
        peak_az = daz_deg[peak_idx[1]]
        ax.plot(peak_az, peak_alt, "cx", markersize=12, markeredgewidth=2)
        ax.annotate(
            f"Peak: ({peak_az:.1f}°, {peak_alt:.1f}°)",
            xy=(peak_az, peak_alt),
            xytext=(5, 5),
            textcoords="offset points",
            color="cyan",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.5),
        )

    # Labels
    ax.set_xlabel("ΔAzimuth (degrees)", fontsize=12)
    ax.set_ylabel("ΔAltitude (degrees)", fontsize=12)

    # Title
    if title is None:
        title = f"Beamformer Image: {source_name.upper()}"
    ax.set_title(title, fontsize=14, fontweight="bold")

    # Colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Beam Response" + (" (log)" if log_scale else ""), fontsize=11)

    plt.tight_layout()
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved beamformer image: {output_path}")
    if close:
        plt.close(fig)
    return fig


def plot_beamformer_with_snr(
    image: np.ndarray,
    daz_deg: np.ndarray,
    dalt_deg: np.ndarray,
    snr_info: dict,
    source_name: str,
    output_path: str | Path | None = None,
    cmap: str = "hot",
    figsize: tuple = (12, 10),
    subtitle: str | None = None,
    close: bool = True,
    symmetric: bool = False,
    xlabel: str = "ΔAzimuth (degrees)",
    ylabel: str = "ΔAltitude (degrees)",
):
    """
    Plot beamformer image with SNR analysis annotations.

    The two dashed circles are the SNR estimator's regions: the peak is
    searched inside the inner circle, and the background median/std come
    from the annulus between the two circles.

    Args:
        image: Beamformer image
        daz_deg, dalt_deg: Coordinate axes
        snr_info: Dict from compute_image_snr()
        source_name: Source name
        output_path: Output path
        cmap: Colormap
        figsize: Figure size
        subtitle: Optional second title line (e.g. frequency band averaged,
            antenna/baseline counts).
        output_path: PNG path; None to skip save.
        close: Close figure after save (default True). Set False for inline.

    Returns: matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=figsize)

    extent = [daz_deg[0], daz_deg[-1], dalt_deg[0], dalt_deg[-1]]

    if symmetric:
        vlim = float(np.nanmax(np.abs(image)))
        clim = {"vmin": -vlim, "vmax": vlim}
    else:
        clim = {}
    im = ax.imshow(
        image,
        origin="lower",
        extent=extent,
        aspect="equal",
        cmap=cmap,
        **clim,
    )

    # Mark center and peak
    ax.plot(0, 0, "w+", markersize=15, markeredgewidth=2, alpha=0.8)

    peak_az, peak_alt = snr_info.get("peak_location", (0, 0))
    ax.plot(peak_az, peak_alt, "cx", markersize=12, markeredgewidth=2)

    # Draw inner and outer circles for SNR computation
    inner_r = snr_info.get("inner_radius_deg", 10)
    outer_r = snr_info.get("outer_radius_deg", 14)

    theta = np.linspace(0, 2 * np.pi, 100)
    ax.plot(inner_r * np.cos(theta), inner_r * np.sin(theta), "c--", linewidth=1, alpha=0.7)
    ax.plot(outer_r * np.cos(theta), outer_r * np.sin(theta), "c--", linewidth=1, alpha=0.7)

    # Labels
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)

    # Title with SNR
    snr = snr_info.get("snr", 0)
    title = f"Beamformer Image: {source_name.upper()} | SNR = {snr:.1f}"
    if subtitle:
        title += f"\n{subtitle}"
    ax.set_title(title, fontsize=14, fontweight="bold")

    # Colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Beam Response", fontsize=11)

    # SNR text box
    snr_text = (
        f"Peak: {snr_info.get('peak', 0):.3e}\n"
        f"Background: {snr_info.get('background_mean', 0):.3e}\n"
        f"Noise (σ): {snr_info.get('background_std', 0):.3e}\n"
        f"SNR: {snr:.1f}"
    )
    ax.text(
        0.02, 0.98, snr_text,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    plt.tight_layout()
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved beamformer image with SNR: {output_path}")
    if close:
        plt.close(fig)
    return fig


def plot_beamformer_image_real(
    image: np.ndarray,
    daz_deg: np.ndarray,
    dalt_deg: np.ndarray,
    source_name: str,
    output_path: str | Path,
    title: str | None = None,
    subtitle: str | None = None,
    cmap: str = "RdBu_r",
    mark_peak: bool = True,
    figsize: tuple = (10, 8),
    vmin: float | None = None,
    vmax: float | None = None,
    symmetric_cbar: bool = True,
) -> None:
    """
    Plot real-valued beamformer image with diverging colormap.

    Unlike plot_beamformer_image, this is designed for images with
    positive and negative values (from beamformed visibilities).

    Args:
        image: Real-valued beamformer image, shape (npix_alt, npix_az)
        daz_deg: Azimuth offset axis in degrees
        dalt_deg: Altitude offset axis in degrees
        source_name: Name of the source (for title)
        output_path: Path to save the figure
        title: Custom title (overrides default)
        subtitle: Additional subtitle text
        cmap: Colormap name (default: RdBu_r for diverging)
        mark_peak: Mark the peak location
        figsize: Figure size
        vmin, vmax: Color scale limits
        symmetric_cbar: If True, make colorbar symmetric around 0
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=figsize)

    # Extent: [left, right, bottom, top] = [az_min, az_max, alt_min, alt_max]
    extent = [daz_deg[0], daz_deg[-1], dalt_deg[0], dalt_deg[-1]]

    # Set up symmetric colorbar if requested
    if symmetric_cbar and (vmin is None or vmax is None):
        abs_max = np.nanmax(np.abs(image))
        vmin = -abs_max if vmin is None else vmin
        vmax = abs_max if vmax is None else vmax

    im = ax.imshow(
        image,
        origin="lower",
        extent=extent,
        aspect="equal",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )

    # Mark peak only
    if mark_peak:
        peak_idx = np.unravel_index(np.nanargmax(image), image.shape)
        peak_alt = dalt_deg[peak_idx[0]]
        peak_az = daz_deg[peak_idx[1]]
        ax.plot(peak_az, peak_alt, "k+", markersize=12, markeredgewidth=2)
        ax.annotate(
            f"Peak: ({peak_az:.1f}°, {peak_alt:.1f}°)",
            xy=(peak_az, peak_alt),
            xytext=(5, 5),
            textcoords="offset points",
            color="black",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7),
        )

    # Labels
    ax.set_xlabel("ΔAzimuth (degrees)", fontsize=12)
    ax.set_ylabel("ΔAltitude (degrees)", fontsize=12)

    # Title
    if title is None:
        title = f"Image of {source_name}"
    full_title = title
    if subtitle:
        full_title += f"\n{subtitle}"
    ax.set_title(full_title, fontsize=12, fontweight="bold")

    # Colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Brightness per pixel", fontsize=11)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Saved beamformer image: {output_path}")


def plot_beamformer_comparison(
    images: list[np.ndarray],
    daz_deg: np.ndarray,
    dalt_deg: np.ndarray,
    labels: list[str],
    source_name: str,
    output_path: str | Path,
    title: str | None = None,
    cmap: str = "RdBu_r",
    figsize: tuple = (12, 5),
    symmetric_cbar: bool = True,
) -> None:
    """
    Plot side-by-side comparison of beamformer images.

    Args:
        images: List of 2D image arrays to compare
        daz_deg, dalt_deg: Coordinate axes (shared)
        labels: List of labels for each image
        source_name: Source name
        output_path: Output path
        title: Optional overall title
        cmap: Colormap
        figsize: Figure size
        symmetric_cbar: Make colorbar symmetric around 0
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n_images = len(images)

    # Create figure with explicit gridspec for proper colorbar placement
    fig = plt.figure(figsize=figsize)

    # Width ratios: images get equal space, colorbar gets less
    width_ratios = [1] * n_images + [0.05]
    gs = fig.add_gridspec(1, n_images + 1, width_ratios=width_ratios, wspace=0.15)

    axes = [fig.add_subplot(gs[0, i]) for i in range(n_images)]
    cax = fig.add_subplot(gs[0, n_images])

    extent = [daz_deg[0], daz_deg[-1], dalt_deg[0], dalt_deg[-1]]

    # Find global vmin/vmax for consistent colorscale
    if symmetric_cbar:
        all_abs_max = max(np.nanmax(np.abs(img)) for img in images)
        vmin, vmax = -all_abs_max, all_abs_max
    else:
        vmin = min(np.nanmin(img) for img in images)
        vmax = max(np.nanmax(img) for img in images)

    for i, (ax, img, label) in enumerate(zip(axes, images, labels)):
        im = ax.imshow(
            img,
            origin="lower",
            extent=extent,
            aspect="equal",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )

        # Mark peak only
        peak_idx = np.unravel_index(np.nanargmax(img), img.shape)
        peak_alt = dalt_deg[peak_idx[0]]
        peak_az = daz_deg[peak_idx[1]]
        ax.plot(peak_az, peak_alt, "k+", markersize=10, markeredgewidth=1.5)

        ax.set_xlabel("ΔAzimuth (°)", fontsize=11)
        ax.set_ylabel("ΔAltitude (°)", fontsize=11)
        ax.set_title(f"{label}\nPeak: ({peak_az:.1f}°, {peak_alt:.1f}°)", fontsize=10)

    # Colorbar on the right
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Brightness per pixel", fontsize=11)

    # Overall title
    if title is None:
        title = f"Image of {source_name}"
    fig.suptitle(title, fontsize=14, fontweight="bold")

    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Saved comparison image: {output_path}")


def plot_source_track(
    times_unix: np.ndarray,
    alt_deg: np.ndarray,
    az_deg: np.ndarray,
    source_name: str,
    output_path: str | Path | None = None,
    figsize: tuple = (12, 5),
    close: bool = True,
):
    """
    Plot source altitude and azimuth track over time.

    Args:
        times_unix: Unix timestamps
        alt_deg: Altitude in degrees
        az_deg: Azimuth in degrees
        source_name: Source name
        output_path: Output path
        figsize: Figure size
    """
    from datetime import datetime, timezone

    times_dt = [datetime.fromtimestamp(t, tz=timezone.utc) for t in times_unix]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True)

    # Altitude
    ax1.plot(times_dt, alt_deg, "b-", linewidth=1.5)
    ax1.axhline(0, color="k", linestyle="--", linewidth=0.5)
    ax1.fill_between(times_dt, 0, alt_deg, where=np.array(alt_deg) > 0,
                     alpha=0.3, color="yellow")
    ax1.set_ylabel("Altitude (degrees)", fontsize=11)
    ax1.set_title(f"{source_name.upper()} Track", fontsize=12, fontweight="bold")
    ax1.grid(True, alpha=0.3)

    # Azimuth
    ax2.plot(times_dt, az_deg, "r-", linewidth=1.5)
    ax2.set_ylabel("Azimuth (degrees)", fontsize=11)
    ax2.set_xlabel("Time (UTC)", fontsize=11)
    ax2.grid(True, alpha=0.3)

    from matplotlib.dates import DateFormatter, AutoDateLocator
    ax2.xaxis.set_major_formatter(DateFormatter("%H:%M"))
    ax2.xaxis.set_major_locator(AutoDateLocator())

    plt.tight_layout()
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved source track: {output_path}")
    if close:
        plt.close(fig)
    return fig
