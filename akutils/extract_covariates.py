# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Raster covariate extraction
# Author: Timm Nawrocki, Alaska Center for Conservation Science
# Last Updated: 2026-12-29
# Usage: Must be executed in a Python 3.12+ installation.
# Description: "Raster covariate extraction" provides resolution-independent functions for extracting exact area-weighted circular means and single-pixel point values from axis-aligned rasters.
# ---------------------------------------------------------------------------

# Define a function to compute exact circle-to-pixel overlap areas on a regular grid
def circle_grid_weights(dx, dy, radius_m, px_w, px_h):
    """
    Compute exact intersection areas (in map units^2) between circles of radius
    `radius_m` and their surrounding (2*pad_r + 1) x (2*pad_c + 1) raster pixels.

    Parameters
    ----------
    dx : array-like, shape (N,)
        Point x-offset from the containing pixel's column-origin edge, in [0, px_w).
    dy : array-like, shape (N,)
        Point y-offset from the containing pixel's row-origin edge, in [0, px_h).
    radius_m : float
        Circle radius in CRS linear units (e.g., meters). Must be > 0.
    px_w : float
        Absolute pixel width in CRS linear units. Must be > 0.
    px_h : float
        Absolute pixel height in CRS linear units. Must be > 0.

    Returns
    -------
    weights : np.ndarray, shape (N, 2*pad_r + 1, 2*pad_c + 1)
        Exact overlap area for each pixel in the neighborhood.
    """
    # Import packages
    import numpy as np

    # Validate that circle radius and pixel dimensions are strictly positive
    if radius_m <= 0:
        raise ValueError('radius_m must be greater than 0.')
    if px_w <= 0 or px_h <= 0:
        raise ValueError('Pixel dimensions px_w and px_h must be greater than 0.')

    # Standardize sub-pixel offsets to 1D float64 arrays
    dx = np.asarray(dx, dtype=np.float64)
    dy = np.asarray(dy, dtype=np.float64)

    # Determine pixel neighborhood padding along columns and rows for any resolution
    pad_c = int(np.ceil(radius_m / px_w))
    pad_r = int(np.ceil(radius_m / px_h))

    # Build pixel boundary coordinates relative to each point center at (0, 0)
    col_edges = np.arange(-pad_c, pad_c + 2, dtype=np.float64) * px_w
    row_edges = np.arange(-pad_r, pad_r + 2, dtype=np.float64) * px_h
    xe = col_edges[None, None, :] - dx[:, None, None]  # (N, 1, nc + 1)
    ye = row_edges[None, :, None] - dy[:, None, None]  # (N, nr + 1, 1)

    # Pre-compute circle radius scalars for exact analytic integration
    R = float(radius_m)
    R2 = R * R

    # Clamp edge distances to the circle radius to evaluate the first-quadrant integral
    u = np.minimum(np.abs(xe), R)
    b = np.minimum(np.abs(ye), R)

    # Compute circle boundary intersection coordinates along x and y
    x_crit = np.sqrt(np.maximum(0.0, (R - b) * (R + b)))
    y_u = np.sqrt(np.maximum(0.0, (R - u) * (R + u)))

    # Evaluate exact first-quadrant overlap area Q(|x|, |y|) = Area([0, |x|] x [0, |y|] intersect disk(R))
    dtheta = np.arctan2(b, x_crit) - np.arctan2(y_u, u)
    Q_part = 0.5 * (u * y_u + x_crit * b + R2 * dtheta)
    Q = np.where(u <= x_crit, u * b, Q_part)

    # Compute signed cumulative area from (0, 0) to (xe, ye) and take 2D finite differences per pixel
    S = np.sign(xe) * np.sign(ye) * Q
    weights = S[:, 1:, 1:] - S[:, :-1, 1:] - S[:, 1:, :-1] + S[:, :-1, :-1]

    # Clamp tiny floating-point rounding negatives to zero and return overlap areas
    return np.maximum(0.0, weights)


# Define a function to pre-compute circular weights, read window, and local indices for a point set
def prepare_extraction_geometry(transform, tx, ty, radius_m):
    """
    Pre-compute exact circular overlap weights, bounding read window, and local
    neighborhood indices for a given affine transform and set of point coordinates.

    Parameters
    ----------
    transform : affine.Affine
        Axis-aligned affine transform of the target raster (`b == 0` and `d == 0`).
    tx : array-like, shape (N,)
        Point x-coordinates in the raster CRS linear units.
    ty : array-like, shape (N,)
        Point y-coordinates in the raster CRS linear units.
    radius_m : float
        Circle radius in CRS linear units (e.g., meters). Must be > 0.

    Returns
    -------
    weights : np.ndarray, shape (N, K)
        Flattened exact pixel overlap areas for each point's neighborhood.
    win : rasterio.windows.Window
        Bounding raster window covering all points and their circular buffers.
    local_r : np.ndarray, shape (N, K)
        Window-relative row indices for each point's neighborhood pixels.
    local_c : np.ndarray, shape (N, K)
        Window-relative column indices for each point's neighborhood pixels.
    """
    # Import packages
    import numpy as np
    from rasterio.windows import Window

    # Reject rotated or sheared rasters and non-positive buffer radii
    if transform.b != 0.0 or transform.d != 0.0:
        raise ValueError('Rotated/sheared rasters are not supported by axis-aligned extraction.')
    if radius_m <= 0:
        raise ValueError('radius_m must be greater than 0.')

    # Standardize coordinate inputs and verify at least one point is provided
    tx = np.asarray(tx, dtype=np.float64)
    ty = np.asarray(ty, dtype=np.float64)
    if len(tx) == 0:
        raise ValueError('Coordinate arrays tx and ty must not be empty.')

    # Extract absolute pixel width and height and compute resolution-dependent padding
    px_w = abs(transform.a)
    px_h = abs(transform.e)
    pad_c = int(np.ceil(radius_m / px_w))
    pad_r = int(np.ceil(radius_m / px_h))

    # Build flattened row and column neighborhood offsets matching circle_grid_weights ordering
    r_offsets = np.arange(-pad_r, pad_r + 1, dtype=np.int64)
    c_offsets = np.arange(-pad_c, pad_c + 1, dtype=np.int64)
    off_r, off_c = np.meshgrid(r_offsets, c_offsets, indexing='ij')
    off_r = off_r.ravel()
    off_c = off_c.ravel()

    # Compute exact floating-point pixel coordinates, containing indices, and sub-pixel offsets
    col_f = (tx - transform.c) / transform.a
    row_f = (ty - transform.f) / transform.e
    cols = np.floor(col_f).astype(np.int64)
    rows = np.floor(row_f).astype(np.int64)
    dx = (col_f - cols) * px_w
    dy = (row_f - rows) * px_h

    # Calculate exact pixel overlap weights and flatten each point's neighborhood
    m = len(tx)
    weights = circle_grid_weights(dx, dy, radius_m, px_w, px_h).reshape(m, -1)

    # Pad the bounding window so every point's circular neighborhood fits inside
    r_min = int(rows.min()) - pad_r
    r_max = int(rows.max()) + pad_r
    c_min = int(cols.min()) - pad_c
    c_max = int(cols.max()) + pad_c

    # Construct the rasterio read window and window-relative neighborhood index arrays
    win = Window(c_min, r_min, c_max - c_min + 1, r_max - r_min + 1)
    local_r = (rows - r_min)[:, None] + off_r[None, :]
    local_c = (cols - c_min)[:, None] + off_c[None, :]

    # Return pre-computed weights, read window, and local neighborhood indices
    return weights, win, local_r, local_c


# Define a function to extract exact area-weighted circular means from a raster
def extract_weighted_means(src, band_indices, band_names, tx, ty,
                           radius_m, nodata_value, out_dtype='int16',
                           geom_cache=None):
    """
    Extract exact area-weighted circular means for a set of points from a
    single- or multi-band axis-aligned raster at any resolution.

    Parameters
    ----------
    src : rasterio.io.DatasetReader
        Open rasterio dataset in the same projected CRS as `tx` and `ty`.
    band_indices : int or sequence of int
        1-based band index or indices to read from `src`.
    band_names : str or sequence of str
        Output dictionary key name(s) corresponding to `band_indices`.
    tx : array-like, shape (N,)
        Point x-coordinates in the raster CRS linear units.
    ty : array-like, shape (N,)
        Point y-coordinates in the raster CRS linear units.
    radius_m : float
        Circle radius in CRS linear units (e.g., meters). Must be > 0.
    nodata_value : int or float
        Value assigned to points with no valid pixels and excluded from means.
    out_dtype : str or np.dtype, default 'int16'
        Output NumPy data type. Integer dtypes round means with `np.rint`.
    geom_cache : dict or None, optional
        Optional cache dictionary scoped to the current `(tx, ty)` point set
        keyed by `(transform, radius_m)` to reuse geometry across aligned rasters.

    Returns
    -------
    results : dict[str, np.ndarray]
        Dictionary mapping each band name to a 1D array of extracted means.
    """
    # Import packages
    import numpy as np

    # Normalize output dtype and band index/name arguments
    out_dtype = np.dtype(out_dtype)
    if isinstance(band_indices, int):
        band_indices = [band_indices]
    if isinstance(band_names, str):
        band_names = [band_names]
    if len(band_indices) != len(band_names):
        raise ValueError('band_indices and band_names must have the same length.')

    # Standardize coordinates and return empty arrays immediately if no points are provided
    tx = np.asarray(tx, dtype=np.float64)
    ty = np.asarray(ty, dtype=np.float64)
    m = len(tx)
    if m == 0:
        return {name: np.empty(0, dtype=out_dtype) for name in band_names}

    # Retrieve cached extraction geometry or compute and store it for this transform and radius
    transform = src.transform
    cache_key = (transform.a, transform.b, transform.c,
                 transform.d, transform.e, transform.f, float(radius_m))
    if geom_cache is not None and cache_key in geom_cache:
        weights, win, local_r, local_c = geom_cache[cache_key]
    else:
        weights, win, local_r, local_c = prepare_extraction_geometry(
            transform, tx, ty, radius_m
        )
        if geom_cache is not None:
            geom_cache[cache_key] = (weights, win, local_r, local_c)

    # Read requested bands as a masked array so out-of-bounds and native nodata pixels are masked
    block = src.read(band_indices, window=win, boundless=True, masked=True)

    # Determine whether extracted means should be rounded to nearest integers and check nodata comparability
    round_output = np.issubdtype(out_dtype, np.integer)
    check_nodata = (
        nodata_value is not None
        and not (isinstance(nodata_value, float) and np.isnan(nodata_value))
    )

    # Compute exact area-weighted means per band while excluding masked, non-finite, and nodata pixels
    results = {}
    for b_idx, name in enumerate(band_names):
        # Gather each point's neighborhood patch and construct the valid-pixel boolean mask
        patch_ma = block[b_idx, local_r, local_c]
        patch = np.asarray(patch_ma.data, dtype=np.float64)
        valid = (~np.ma.getmaskarray(patch_ma)) & np.isfinite(patch)
        if check_nodata:
            valid = valid & (patch != nodata_value)

        # Sum valid pixel weights and weighted values across each point's neighborhood
        w_valid = np.where(valid, weights, 0.0)
        w_sum = w_valid.sum(axis=1)
        val_sum = (np.where(valid, patch, 0.0) * w_valid).sum(axis=1)

        # Initialize output means with nodata and populate points with positive valid area
        means = np.full(m, nodata_value, dtype=np.float64)
        has_data = w_sum > 0.0
        if round_output:
            means[has_data] = np.rint(val_sum[has_data] / w_sum[has_data])
        else:
            means[has_data] = val_sum[has_data] / w_sum[has_data]

        # Cast band results to target output dtype
        results[name] = means.astype(out_dtype)

    # Return dictionary of extracted covariate arrays
    return results


# Define a function to extract single-pixel values at point coordinates using one windowed read
def extract_point_values(src, tx, ty, nodata_value, out_dtype='int16', band_idx=1):
    """
    Extract exact single-pixel values for a set of points from an axis-aligned
    raster at any resolution using a single windowed read.

    Parameters
    ----------
    src : rasterio.io.DatasetReader
        Open rasterio dataset in the same CRS as `tx` and `ty`.
    tx : array-like, shape (N,)
        Point x-coordinates in the raster CRS units.
    ty : array-like, shape (N,)
        Point y-coordinates in the raster CRS units.
    nodata_value : int or float
        Value assigned to out-of-bounds, masked, or nodata point locations.
    out_dtype : str or np.dtype, default 'int16'
        Output NumPy data type.
    band_idx : int, default 1
        1-based band index to sample from `src`.

    Returns
    -------
    out : np.ndarray, shape (N,)
        1D array of extracted pixel values cast to `out_dtype`.
    """
    # Import packages
    import numpy as np
    from rasterio.windows import Window

    # Normalize output dtype and coordinates, returning immediately for empty inputs
    out_dtype = np.dtype(out_dtype)
    tx = np.asarray(tx, dtype=np.float64)
    ty = np.asarray(ty, dtype=np.float64)
    if len(tx) == 0:
        return np.empty(0, dtype=out_dtype)

    # Validate that the raster transform is axis-aligned
    transform = src.transform
    if transform.b != 0.0 or transform.d != 0.0:
        raise ValueError('Rotated/sheared rasters are not supported by axis-aligned extraction.')

    # Convert map coordinates to containing pixel row and column indices
    cols = np.floor((tx - transform.c) / transform.a).astype(np.int64)
    rows = np.floor((ty - transform.f) / transform.e).astype(np.int64)

    # Determine bounding window extents covering all query points
    r_min, r_max = int(rows.min()), int(rows.max())
    c_min, c_max = int(cols.min()), int(cols.max())

    # Read bounding window with boundless masking to safely handle out-of-bounds and nodata pixels
    win = Window(c_min, r_min, c_max - c_min + 1, r_max - r_min + 1)
    block = src.read(band_idx, window=win, boundless=True, masked=True)

    # Sample values at window-relative indices and build a validity mask before casting
    vals_ma = block[rows - r_min, cols - c_min]
    raw_vals = np.asarray(vals_ma.data)
    valid = ~np.ma.getmaskarray(vals_ma)
    if np.issubdtype(raw_vals.dtype, np.floating):
        valid = valid & np.isfinite(raw_vals)
    if nodata_value is not None and not (isinstance(nodata_value, float) and np.isnan(nodata_value)):
        valid = valid & (raw_vals != nodata_value)

    # Fill output array with nodata and assign cast values only at valid locations
    out = np.full(len(tx), nodata_value, dtype=out_dtype)
    out[valid] = raw_vals[valid].astype(out_dtype)

    # Return extracted single-pixel values
    return out
