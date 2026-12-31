def apply_smoothing_filter(input_array, window_size=3, iterations=1, threshold=None, nodata_value=-128):
    """
    Smooths rasters by replacing valid pixels with the majority value of their
    valid neighborhood using separable 1D prefix sums. Nodata pixels are ignored
    during neighborhood counts and are neither overwritten nor allowed to
    overwrite valid pixels.

    Parameters:
    - input_array: 2D numpy array to be smoothed.
    - window_size: Odd integer (3, 5, 7, 9) defining the grid size. 3 means 3x3 (9 pixels).
    - iterations: Number of times to run the filter. More passes = more organic rounding.
    - threshold: Minimum number of matching valid neighbors required to change a pixel.
                 If None, defaults to a strict majority of valid neighbors in the window.
    - nodata_value: Value representing nodata pixels (ignored in counts and preserved).
                    If None, no pixel values are treated as nodata and array borders are ignored.
    """
    # Import packages
    import numpy as np

    # Raise an error for invalid window sizes
    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("Window size must be a positive odd number (e.g., 3, 5, 7).")

    # Prepare the input data
    filtered_array = np.asarray(input_array).copy()
    if filtered_array.ndim != 2:
        raise ValueError("Input array must be 2-dimensional.")
    if iterations <= 0 or window_size == 1 or filtered_array.size == 0:
        return filtered_array

    pad_width = window_size // 2
    rows, cols = filtered_array.shape

    # Determine valid pixels once (nodata mask remains invariant across iterations)
    if nodata_value is None:
        valid_mask = np.ones((rows, cols), dtype=bool)
        pad_with_nodata = False
    else:
        valid_mask = (filtered_array != nodata_value)
        if not np.any(valid_mask):
            return filtered_array
        # Check whether nodata_value fits safely in the array dtype for edge padding
        if np.issubdtype(filtered_array.dtype, np.integer):
            info = np.iinfo(filtered_array.dtype)
            pad_with_nodata = (info.min <= nodata_value <= info.max)
        else:
            pad_with_nodata = True

    # Pre-allocate reusable buffers for separable 1D prefix sums
    vert_buf = np.empty((rows + 2 * pad_width + 1, cols + 2 * pad_width), dtype=np.int32)
    vert_buf[0, :] = 0
    vert_sum = np.empty((rows, cols + 2 * pad_width), dtype=np.int32)
    horiz_buf = np.empty((rows, cols + 2 * pad_width + 1), dtype=np.int32)
    horiz_buf[:, 0] = 0
    counts = np.empty((rows, cols), dtype=np.int32)

    def _window_sum(mask_2d):
        np.cumsum(mask_2d, axis=0, dtype=np.int32, out=vert_buf[1:])
        np.subtract(vert_buf[window_size:], vert_buf[:-window_size], out=vert_sum)
        np.cumsum(vert_sum, axis=1, dtype=np.int32, out=horiz_buf[:, 1:])
        np.subtract(horiz_buf[:, window_size:], horiz_buf[:, :-window_size], out=counts)
        return counts

    # Precompute valid-neighbor majority threshold if none is provided
    padded_valid = np.pad(valid_mask, pad_width=pad_width, mode='constant', constant_values=False)
    if threshold is None:
        effective_threshold = (_window_sum(padded_valid) // 2 + 1).copy()
        strict_majority = True
    else:
        effective_threshold = threshold
        strict_majority = threshold > (window_size ** 2) // 2

    for _ in range(iterations):
        # Identify valid classes present in the array (sorted ascending)
        classes = np.unique(filtered_array[valid_mask])
        if classes.size <= 1:
            break

        # Pad the array so out-of-bounds pixels are excluded from class counts
        pad_val = nodata_value if pad_with_nodata else 0
        padded = np.pad(
            filtered_array,
            pad_width=pad_width,
            mode='constant',
            constant_values=pad_val
        )

        if strict_majority:
            next_array = filtered_array.copy()
            for c in classes:
                class_mask = (padded == c) if pad_with_nodata else ((padded == c) & padded_valid)
                _window_sum(class_mask)
                replace_mask = valid_mask & (counts >= effective_threshold)
                next_array[replace_mask] = c
            filtered_array = next_array
        else:
            best_count = np.zeros((rows, cols), dtype=np.int32)
            best_class = filtered_array.copy()
            for c in classes:
                class_mask = (padded == c) if pad_with_nodata else ((padded == c) & padded_valid)
                _window_sum(class_mask)
                # Strict '>' preserves ascending tie-breaking
                better = counts > best_count
                best_count[better] = counts[better]
                best_class[better] = c
            replace_mask = valid_mask & (best_count >= effective_threshold)
            filtered_array = np.where(replace_mask, best_class, filtered_array)

    return filtered_array

def categorical_nibble(input_array, nodata_value):
    """
    Replaces nodata value with nearest adjacent valid categorical value. Works only for categorical data.

    Parameters:
    - input_array: 2D numpy array to be nibbled.
    - nodata_value: Value used to pad the edges of the array.
    """
    # Import packages
    from scipy.ndimage import distance_transform_edt

    # Create a boolean mask of the valid data
    valid_mask = (input_array != nodata_value)

    # If the array is entirely nodata or has no nodata, return as is
    if not valid_mask.any() or valid_mask.all():
        return input_array.copy()

    # Return indices of the nearest valid pixels
    _, indices = distance_transform_edt(~valid_mask, return_indices=True)

    # Map the nearest valid values to the entire array
    nibbled_array = input_array[tuple(indices)]

    return nibbled_array
