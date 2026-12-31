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

def bridge_narrow_gaps(input_array, max_gap=2, include_diagonals=False, exclude_classes=None, nodata_value=-128):
    """
    Merges contiguous areas of the same class separated by 1 to max_gap pixels.
    Operates in O(H * W) time independent of the number of classes and ignores nodata.

    Parameters:
    - input_array: 2D numpy array of categorical values.
    - max_gap: Maximum gap width in pixels to bridge (1 or 2).
    - include_diagonals: If True, also bridges 45-degree diagonal gaps (handles curved boundaries).
    - exclude_classes: Optional iterable of class values that should never be overwritten
                       (e.g., [8, 11] to protect open water / ocean channels).
    - nodata_value: Nodata value to ignore and preserve.
    """
    import numpy as np

    arr = np.asarray(input_array)
    if arr.ndim != 2:
        raise ValueError("Input array must be 2-dimensional.")
    out = arr.copy()
    rows, cols = arr.shape

    directions = [(0, 1), (1, 0)]
    if include_diagonals:
        directions += [(1, 1), (1, -1)]

    # Pixels that cannot be overwritten (nodata + optional protected classes)
    protected = np.zeros((rows, cols), dtype=bool)
    if nodata_value is not None:
        protected |= (arr == nodata_value)
    if exclude_classes is not None:
        protected |= np.isin(arr, list(exclude_classes))

    filled_mask = np.zeros((rows, cols), dtype=bool)

    # Resolve shorter gaps first (1 px before 2 px)
    for gap in range(1, max_gap + 1):
        step = gap + 1
        claim_count = np.zeros((rows, cols), dtype=np.uint8)
        claimed_class = np.empty((rows, cols), dtype=arr.dtype)

        for dr, dc in directions:
            r_start = 0 if dr >= 0 else -step * dr
            r_end = rows - step * dr if dr >= 0 else rows
            c_start = 0 if dc >= 0 else -step * dc
            c_end = cols - step * dc if dc >= 0 else cols
            if r_end <= r_start or c_end <= c_start:
                continue

            a = arr[r_start:r_end, c_start:c_end]
            b = arr[r_start + step * dr : r_end + step * dr,
                    c_start + step * dc : c_end + step * dc]

            same_anchor = (a == b) if nodata_value is None else ((a == b) & (a != nodata_value))
            if not np.any(same_anchor):
                continue

            # Every pixel inside the gap must be non-protected and a different class from the anchors
            gap_valid = same_anchor.copy()
            for k in range(1, gap + 1):
                r_s = slice(r_start + k * dr, r_end + k * dr)
                c_s = slice(c_start + k * dc, c_end + k * dc)
                mid = arr[r_s, c_s]
                gap_valid &= (~protected[r_s, c_s]) & (mid != a)
            if not np.any(gap_valid):
                continue

            # Record claims; agreeing directions do not count as a conflict
            for k in range(1, gap + 1):
                r_s = slice(r_start + k * dr, r_end + k * dr)
                c_s = slice(c_start + k * dc, c_end + k * dc)
                sub_valid = gap_valid & (~filled_mask[r_s, c_s])
                if np.any(sub_valid):
                    already = claim_count[r_s, c_s] > 0
                    same_claim = already & (claimed_class[r_s, c_s] == a)
                    claim_count[r_s, c_s] += (sub_valid & (~same_claim))
                    first = sub_valid & (~already)
                    claimed_class[r_s, c_s][first] = a[first]

        # Apply only unambiguous claims
        apply_mask = (claim_count == 1) & (~filled_mask)
        out[apply_mask] = claimed_class[apply_mask]
        filled_mask |= apply_mask

    return out

def sieve_no_fill(input_array, size, connectivity=4, no_fill_classes=(8,), nodata_value=-128):
    """
    Runs rasterio.features.sieve while preventing classes in no_fill_classes from
    filling into any other class. Small (< size) patches of no_fill_classes are still
    removed and replaced by valid non-excluded neighbors in a second pass.
    """
    import numpy as np
    from rasterio import features
    from scipy import ndimage

    arr = np.asarray(input_array).astype(np.int16, copy=False)
    size = int(size)
    if size <= 1 or arr.size == 0:
        return arr.copy()
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8.")

    valid_mask = (
        np.ones(arr.shape, dtype=bool)
        if nodata_value is None
        else (arr != nodata_value)
    )
    if not np.any(valid_mask):
        return arr.copy()

    no_fill_list = list(no_fill_classes)
    excl_mask = np.isin(arr, no_fill_list)
    if not np.any(excl_mask):
        return features.sieve(
            arr, size=size, connectivity=connectivity, mask=valid_mask.astype(np.uint8)
        )

    # Pass 1: mask out no_fill_classes and nodata so they cannot fill into other classes
    pass1_mask = (~excl_mask) & valid_mask
    if not np.any(pass1_mask):
        return arr.copy()

    sieved = features.sieve(
        arr, size=size, connectivity=connectivity, mask=pass1_mask.astype(np.uint8)
    )

    # Pass 2: locate < size components of each excluded class (labeled separately)
    struct = ndimage.generate_binary_structure(2, 1 if connectivity == 4 else 2)
    small_excl = np.zeros(arr.shape, dtype=bool)
    large_excl = np.zeros(arr.shape, dtype=bool)

    for c in no_fill_list:
        c_mask = (sieved == c)
        if not np.any(c_mask):
            continue
        labels, num = ndimage.label(c_mask, structure=struct)
        if num == 0:
            continue
        counts = np.bincount(labels.ravel())
        is_small = counts < size
        is_small[0] = False  # background is never a small excluded patch
        c_small = is_small[labels]
        small_excl |= c_small
        large_excl |= (c_mask & ~c_small)

    if np.any(small_excl):
        pass2_mask = (~large_excl) & valid_mask
        sieved2 = features.sieve(
            sieved, size=size, connectivity=connectivity, mask=pass2_mask.astype(np.uint8)
        )
        # Update only the small excluded pixels, never overwriting with another excluded class
        replace_mask = small_excl & (~np.isin(sieved2, no_fill_list))
        sieved = np.where(replace_mask, sieved2, sieved)

    return sieved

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
