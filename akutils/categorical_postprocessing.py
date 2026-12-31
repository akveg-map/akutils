def apply_smoothing_filter(input_array, window_size=3, iterations=1, threshold=None, nodata_value=-128):
    """
    Smooths rasters by replacing pixels with the majority value of their neighborhood.
    Works for both binary and multi-categorical data using separable 1D prefix sums.

    Parameters:
    - input_array: 2D numpy array to be smoothed.
    - window_size: Odd integer (3, 5, 7, 9) defining the grid size. 3 means 3x3 (9 pixels).
    - iterations: Number of times to run the filter. More passes = more organic rounding.
    - threshold: Minimum number of matching neighbors required to change a pixel.
                 If None, it defaults to a simple absolute majority.
    - nodata_value: Value used to pad the edges of the array.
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

    # Calculate simple majority threshold if none is provided
    if threshold is None:
        threshold = (window_size ** 2) // 2 + 1

    # Strict majority means at most one class can meet threshold per pixel
    strict_majority = threshold > (window_size ** 2) // 2

    # Pre-allocate reusable buffers for separable 1D prefix sums
    vert_buf = np.empty((rows + 2 * pad_width + 1, cols + 2 * pad_width), dtype=np.int32)
    vert_buf[0, :] = 0
    vert_sum = np.empty((rows, cols + 2 * pad_width), dtype=np.int32)
    horiz_buf = np.empty((rows, cols + 2 * pad_width + 1), dtype=np.int32)
    horiz_buf[:, 0] = 0
    counts = np.empty((rows, cols), dtype=np.int32)

    for _ in range(iterations):
        # Pad the array to prevent edge shrinking
        padded = np.pad(
            filtered_array,
            pad_width=pad_width,
            mode='constant',
            constant_values=nodata_value
        )

        # Identify unique classes present in the padded array (sorted ascending)
        classes = np.unique(padded)
        if classes.size <= 1:
            break

        if strict_majority:
            next_array = filtered_array.copy()
            for c in classes:
                # Separable box sum: vertical window sum, then horizontal window sum
                np.cumsum(padded == c, axis=0, dtype=np.int32, out=vert_buf[1:])
                np.subtract(vert_buf[window_size:], vert_buf[:-window_size], out=vert_sum)
                np.cumsum(vert_sum, axis=1, dtype=np.int32, out=horiz_buf[:, 1:])
                np.subtract(horiz_buf[:, window_size:], horiz_buf[:, :-window_size], out=counts)

                next_array[counts >= threshold] = c
            filtered_array = next_array
        else:
            best_count = np.zeros((rows, cols), dtype=np.int32)
            best_class = filtered_array.copy()
            for c in classes:
                # Separable box sum: vertical window sum, then horizontal window sum
                np.cumsum(padded == c, axis=0, dtype=np.int32, out=vert_buf[1:])
                np.subtract(vert_buf[window_size:], vert_buf[:-window_size], out=vert_sum)
                np.cumsum(vert_sum, axis=1, dtype=np.int32, out=horiz_buf[:, 1:])
                np.subtract(horiz_buf[:, window_size:], horiz_buf[:, :-window_size], out=counts)

                # Strict '>' preserves ascending tie-breaking identical to scipy.stats.mode
                better = counts > best_count
                best_count[better] = counts[better]
                best_class[better] = c
            filtered_array = np.where(best_count >= threshold, best_class, filtered_array)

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
