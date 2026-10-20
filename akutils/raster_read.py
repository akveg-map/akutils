def raster_bounds(area_file):
    """
    Description: calculates bounds of a raster using rasterio
    Inputs: 'area_file' -- file path to the raster from which to calculate bounds
    Returned Value: returns raster bounds
    Preconditions: requires rasterio
    """
    # Import packages
    import rasterio

    # Get the bounds for the area of interest
    with rasterio.open(area_file) as area_raster:
        area_bounds = area_raster.bounds
        area_raster.close()

    # Return bounds
    return area_bounds

# Define a function to read raster block
def read_raster_block(input_raster, window_bounds, band_idx=1, fill_value=None):
    """
    Description: Reads a raster block using a pre-defined window with rasterio,
                 supporting boundless reads padded with the dataset nodata value.
    Inputs: 'input_raster'  -- A raster object opened with rasterio
            'window_bounds' -- A pre-calculated window (left, bottom, right, top)
            'band_idx'      -- The index of the band to read (defaults to 1)
            'fill_value'    -- Optional explicit fill value for out-of-bounds pixels
                               (defaults to the raster nodata value)
    Returned Value: Returns raster data block as a numpy array
    Preconditions: Requires rasterio
    """
    from rasterio.windows import from_bounds

    # Adapt input window to input raster grid transform
    input_window = from_bounds(
        *window_bounds,
        transform=input_raster.transform
    ).round_offsets().round_lengths()

    # Retrieve band nodata value if fill_value is not explicitly provided
    if fill_value is None:
        if input_raster.nodatavals and len(input_raster.nodatavals) >= band_idx:
            fill_value = input_raster.nodatavals[band_idx - 1]
        else:
            fill_value = input_raster.nodata

    # Read raster data within window using boundless read
    output_block = input_raster.read(
        band_idx,
        window=input_window,
        boundless=True,
        fill_value=fill_value,
        masked=False
    )

    return output_block
