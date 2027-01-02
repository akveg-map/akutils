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

def bridge_class_along_mask(
    seed_mask,
    allow_mask,
    max_dist_m=2000.0,
    pixel_size_m=10.0,
    widen_within_allow_px=0,
    four_connected_path=True,
    seed_connectivity=4
):
    """Connect separate components of seed_mask along shortest paths through
    allow_mask whose total path length is <= max_dist_m.

    Parameters
    ----------
    seed_mask : 2D array-like of bool (or 0/1)
        Binary mask of features/components to connect.
    allow_mask : 2D array-like of bool (or 0/1)
        Binary mask of pixels permitted to be traversed and bridged.
    max_dist_m : float, default 2000.0
        Maximum geodesic bridge length in the same units as pixel_size_m.
    pixel_size_m : float, default 10.0
        Square pixel size (e.g., 10.0 for 10 m rasters, or 1.0 for pixel units).
    widen_within_allow_px : int, default 0
        Optional circular dilation radius (in pixels) applied to traced bridges,
        strictly clipped to valid allow_mask pixels.
    four_connected_path : bool, default True
        If True, fills diagonal corner steps using valid allow_mask pixels so
        traced paths remain 4-connected where allow_mask permits.
    seed_connectivity : {4, 8}, default 4
        Connectivity used to label separate components of seed_mask. Use 4 to
        match 4-connected sieving so diagonally touching polygons are bridged.

    Returns
    -------
    bridge_mask : 2D ndarray of bool
        Boolean mask of newly bridged pixels (subset of allow_mask & ~seed_mask).
    """

    # Import packages
    import math
    import numpy as np
    from scipy import ndimage
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    seed_mask = np.asarray(seed_mask, dtype=bool)
    allow_mask = np.asarray(allow_mask, dtype=bool)

    if seed_mask.ndim != 2 or seed_mask.shape != allow_mask.shape:
        raise ValueError('seed_mask and allow_mask must be 2D arrays with identical shapes.')
    if pixel_size_m <= 0:
        raise ValueError('pixel_size_m must be greater than 0.')
    if seed_connectivity not in (4, 8):
        raise ValueError('seed_connectivity must be 4 or 8.')
    if max_dist_m <= 0:
        return np.zeros(seed_mask.shape, dtype=bool)

    struct4 = np.array([
        [0, 1, 0],
        [1, 1, 1],
        [0, 1, 0]
    ], dtype=bool)
    struct8 = np.ones((3, 3), dtype=bool)
    seed_struct = struct4 if seed_connectivity == 4 else struct8

    seed_labels, n_seed = ndimage.label(seed_mask, structure=seed_struct)
    if n_seed < 2:
        return np.zeros(seed_mask.shape, dtype=bool)

    allow_only = allow_mask & (~seed_mask)
    if not np.any(allow_only):
        return np.zeros(seed_mask.shape, dtype=bool)

    # Exact Euclidean pre-filter: any pixel on a <= max_dist_m bridge is <= max_dist_m / 2 from seed
    half_dist_px = (0.5 * max_dist_m) / pixel_size_m + 2.0
    allow_only &= (ndimage.distance_transform_edt(~seed_mask) <= half_dist_px)
    if not np.any(allow_only):
        return np.zeros(seed_mask.shape, dtype=bool)

    # Keep only allow_only components adjacent to >= 2 distinct seed components
    allow_labels, n_allow = ndimage.label(allow_only, structure=struct8)
    if n_allow == 0:
        return np.zeros(seed_mask.shape, dtype=bool)

    h, w = seed_mask.shape
    adj_allow_lbl = []
    adj_seed_lbl = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            r0, r1 = max(0, -dr), h - max(0, dr)
            c0, c1 = max(0, -dc), w - max(0, dc)
            a_sub = allow_labels[r0:r1, c0:c1]
            s_sub = seed_labels[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
            m = (a_sub > 0) & (s_sub > 0)
            if np.any(m):
                adj_allow_lbl.append(a_sub[m])
                adj_seed_lbl.append(s_sub[m])

    if not adj_allow_lbl:
        return np.zeros(seed_mask.shape, dtype=bool)

    all_a = np.concatenate(adj_allow_lbl)
    all_s = np.concatenate(adj_seed_lbl)
    keys = (all_a.astype(np.uint64) << 32) | all_s.astype(np.uint64)
    ukeys = np.unique(keys)
    ua = (ukeys >> 32).astype(np.int32)
    counts = np.bincount(ua, minlength=n_allow + 1)
    valid_allow = (counts >= 2)[allow_labels]

    if not np.any(valid_allow):
        return np.zeros(seed_mask.shape, dtype=bool)

    # Tiny interior tie-breaker so equal-length paths follow corridor centerlines
    corridor_edt = ndimage.distance_transform_edt(valid_allow | seed_mask)

    # Build compact weighted pixel graph on valid_allow + one super-node per touching seed component
    pix_rows, pix_cols = np.nonzero(valid_allow)
    n_pix = len(pix_rows)
    node_id = np.full((h, w), -1, dtype=np.int32)
    node_id[pix_rows, pix_cols] = np.arange(n_pix, dtype=np.int32)

    node_pen = (1e-3 / (corridor_edt[pix_rows, pix_cols] + 0.5)).astype(np.float32)

    card_w = float(pixel_size_m)
    diag_w = float(pixel_size_m * math.sqrt(2.0))

    u_list, v_list, w_list = [], [], []
    for dr, dc, weight in [(0, 1, card_w), (1, 0, card_w), (1, 1, diag_w), (1, -1, diag_w)]:
        r0, r1 = max(0, -dr), h - max(0, dr)
        c0, c1 = max(0, -dc), w - max(0, dc)
        id1 = node_id[r0:r1, c0:c1]
        id2 = node_id[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
        m = (id1 >= 0) & (id2 >= 0)
        if np.any(m):
            a = id1[m]
            b = id2[m]
            wt = (weight * (1.0 + 0.5 * (node_pen[a] + node_pen[b]))).astype(np.float32)
            u_list.extend([a, b])
            v_list.extend([b, a])
            w_list.extend([wt, wt])

    seed_u, seed_comp, seed_w = [], [], []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            weight = card_w if (dr == 0 or dc == 0) else diag_w
            r0, r1 = max(0, -dr), h - max(0, dr)
            c0, c1 = max(0, -dc), w - max(0, dc)
            id1 = node_id[r0:r1, c0:c1]
            s2 = seed_labels[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
            m = (id1 >= 0) & (s2 > 0)
            if np.any(m):
                a = id1[m]
                seed_u.append(a)
                seed_comp.append(s2[m])
                seed_w.append((weight * (1.0 + node_pen[a])).astype(np.float32))

    if not seed_u:
        return np.zeros(seed_mask.shape, dtype=bool)

    su = np.concatenate(seed_u)
    sc = np.concatenate(seed_comp)
    sw = np.concatenate(seed_w)

    active_seeds, sc_inv = np.unique(sc, return_inverse=True)
    n_active_seeds = len(active_seeds)
    if n_active_seeds < 2:
        return np.zeros(seed_mask.shape, dtype=bool)
    super_nodes = (n_pix + sc_inv).astype(np.int32)

    # Deduplicate (allow_pixel, seed_super_node) edges keeping minimum weight
    seed_edge_key = (su.astype(np.uint64) << 32) | super_nodes.astype(np.uint64)
    order = np.lexsort((sw, seed_edge_key))
    seed_edge_key_s = seed_edge_key[order]
    keep = np.empty(len(seed_edge_key_s), dtype=bool)
    keep[0] = True
    keep[1:] = seed_edge_key_s[1:] != seed_edge_key_s[:-1]
    keep_idx = order[keep]
    su_dedup = su[keep_idx]
    sn_dedup = super_nodes[keep_idx]
    sw_dedup = sw[keep_idx]

    u_list.extend([su_dedup, sn_dedup])
    v_list.extend([sn_dedup, su_dedup])
    w_list.extend([sw_dedup, sw_dedup])

    all_u = np.concatenate(u_list)
    all_v = np.concatenate(v_list)
    all_w = np.concatenate(w_list)

    n_nodes = n_pix + n_active_seeds
    graph = csr_matrix((all_w, (all_u, all_v)), shape=(n_nodes, n_nodes))

    # Multi-source Dijkstra from all seed super-nodes simultaneously
    sources = np.arange(n_pix, n_nodes, dtype=np.int32)
    max_total_len = (max_dist_m + pixel_size_m) * 1.001
    dijkstra_limit = 0.5 * max_total_len + diag_w * 1.001
    dist, pred, nearest_src = dijkstra(
        graph,
        directed=False,
        indices=sources,
        return_predecessors=True,
        min_only=True,
        limit=dijkstra_limit
    )

    # Find shortest Voronoi-boundary crossing edge for each component pair within max_dist_m
    half = all_u < all_v
    eu, ev, ew = all_u[half], all_v[half], all_w[half]
    src_u, src_v = nearest_src[eu], nearest_src[ev]
    valid_cross = (src_u >= 0) & (src_v >= 0) & (src_u != src_v)
    if not np.any(valid_cross):
        return np.zeros(seed_mask.shape, dtype=bool)

    cu, cv, cw = eu[valid_cross], ev[valid_cross], ew[valid_cross]
    csu, csv = src_u[valid_cross], src_v[valid_cross]
    total_len = dist[cu] + cw + dist[cv]
    within = total_len <= max_total_len
    if not np.any(within):
        return np.zeros(seed_mask.shape, dtype=bool)

    cu, cv = cu[within], cv[within]
    csu, csv = csu[within], csv[within]
    total_len = total_len[within]

    pmin = np.minimum(csu, csv)
    pmax = np.maximum(csu, csv)
    pair_key = (pmin.astype(np.uint64) << 32) | pmax.astype(np.uint64)
    p_order = np.lexsort((total_len, pair_key))
    pair_key_s = pair_key[p_order]
    best_mask = np.empty(len(pair_key_s), dtype=bool)
    best_mask[0] = True
    best_mask[1:] = pair_key_s[1:] != pair_key_s[:-1]
    best_idx = p_order[best_mask]

    # Trace shortest paths back to their respective seed components
    bridged_nodes = np.zeros(n_pix, dtype=bool)
    for idx in best_idx:
        for start_node in (cu[idx], cv[idx]):
            curr = int(start_node)
            while 0 <= curr < n_pix and not bridged_nodes[curr]:
                bridged_nodes[curr] = True
                curr = int(pred[curr])

    bridge_mask = np.zeros((h, w), dtype=bool)
    b_idx = np.nonzero(bridged_nodes)[0]
    bridge_mask[pix_rows[b_idx], pix_cols[b_idx]] = True

    # Ensure 4-connectivity along diagonal bridge steps using only valid_allow pixels
    if four_connected_path and np.any(bridge_mask):
        combined = bridge_mask | seed_mask
        m1 = (
            combined[:-1, :-1] & combined[1:, 1:]
            & (bridge_mask[:-1, :-1] | bridge_mask[1:, 1:])
            & (~combined[1:, :-1]) & (~combined[:-1, 1:])
        )
        if np.any(m1):
            rr, cc = np.nonzero(m1)
            use_a = valid_allow[rr + 1, cc]
            use_b = (~use_a) & valid_allow[rr, cc + 1]
            bridge_mask[rr[use_a] + 1, cc[use_a]] = True
            bridge_mask[rr[use_b], cc[use_b] + 1] = True
        m2 = (
            combined[:-1, 1:] & combined[1:, :-1]
            & (bridge_mask[:-1, 1:] | bridge_mask[1:, :-1])
            & (~combined[:-1, :-1]) & (~combined[1:, 1:])
        )
        if np.any(m2):
            rr, cc = np.nonzero(m2)
            use_a = valid_allow[rr, cc]
            use_b = (~use_a) & valid_allow[rr + 1, cc + 1]
            bridge_mask[rr[use_a], cc[use_a]] = True
            bridge_mask[rr[use_b] + 1, cc[use_b] + 1] = True

    # Optionally widen bridge centerline strictly inside valid_allow
    if widen_within_allow_px > 0 and np.any(bridge_mask):
        r = int(widen_within_allow_px)
        yg, xg = np.ogrid[-r:r + 1, -r:r + 1]
        disk = (xg ** 2 + yg ** 2) <= (r ** 2)
        bridge_mask = ndimage.binary_dilation(bridge_mask, structure=disk) & valid_allow

    return bridge_mask
