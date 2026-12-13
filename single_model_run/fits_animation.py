"""Make an animation (GIF or MP4) from a folder of FITS images."""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter


def _natural_key(path):
    """Sort 'img2.fits' before 'img10.fits'."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


def _load_image(path, hdu=None):
    """Return a 2D float array from a FITS file."""
    with fits.open(path) as hdul:
        if hdu is None:
            # first HDU that actually contains image data
            hdu = next(i for i, h in enumerate(hdul) if h.data is not None)
        data = np.asarray(hdul[hdu].data, dtype=float)
    while data.ndim > 2:  # e.g. (1, ny, nx) cubes: take the first slice
        data = data[0]
    return data


def fits_to_animation(
    folder,
    output="animation.gif",
    pattern="*.fits",
    fps=10,
    cmap="gray",
    percentile=(1, 99),
    fixed_scale=True,
    hdu=None,
    show_title=True,
    dpi=100,
):
    """
    Create an animation from all FITS images in a folder.

    Parameters
    ----------
    folder : str or Path
        Folder containing the FITS files.
    output : str or Path
        Output file. ".gif" uses Pillow, ".mp4" uses ffmpeg (must be installed).
    pattern : str
        Glob pattern for files, e.g. "*.fits" or "frame_*.fits".
    fps : int
        Frames per second (higher = faster).
    cmap : str
        Matplotlib colormap.
    percentile : (float, float)
        Lower/upper percentile used for the color scale (clips outliers).
    fixed_scale : bool
        True: same color scale for all frames (shows real brightness changes).
        False: rescale every frame individually.
    hdu : int or None
        Which HDU to read. None = first HDU with image data.
    show_title : bool
        Show the file name above each frame.
    dpi : int
        Resolution of the output.

    Returns
    -------
    Path to the written file.
    """
    folder = Path(r"single_model_run/validation_progress")
    files = sorted(folder.glob(pattern), key=_natural_key)
    if not files:
        raise FileNotFoundError(f"No files matching '{pattern}' in {folder}")

    frames = [_load_image(f, hdu) for f in files]

    def limits(img):
        return np.nanpercentile(img, percentile)

    if fixed_scale:
        vmin, vmax = limits(np.stack(frames))
    else:
        vmin, vmax = limits(frames[0])

    fig, ax = plt.subplots()
    im = ax.imshow(frames[0], cmap=cmap, vmin=vmin, vmax=vmax, origin="lower")
    ax.axis("off")
    title = ax.set_title(files[0].name) if show_title else None

    def update(i):
        im.set_data(frames[i])
        if not fixed_scale:
            im.set_clim(*limits(frames[i]))
        if title is not None:
            title.set_text(files[i].name)
        return (im,)

    anim = FuncAnimation(fig, update, frames=len(frames), blit=False)

    output = Path(output)
    if output.suffix.lower() == ".mp4":
        writer = FFMpegWriter(fps=fps)
    else:
        writer = PillowWriter(fps=fps)
    anim.save(output, writer=writer, dpi=dpi)
    plt.close(fig)
    print(f"Saved {len(files)} frames to {output}")
    return output


if __name__ == "__main__":
    import sys

    fits_to_animation(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "animation.gif")