import argparse
import os

import geopandas as gpd
import imageio
import numpy as np
import openeo
import xarray as xr
from shapely.geometry import box


# 1. Load the shapefile
def load_shapefile(shapefile_path):
    gdf = gpd.read_file(shapefile_path)
    print("Shapefile CRS:", gdf.crs)
    return gdf


# 2. Split the ROI in grids of the desired boundaries
def create_grid(roi, lat_increment=0.0285, lon_increment=0.0426):
    minx, miny, maxx, maxy = roi.total_bounds
    x_coords = list(frange(minx, maxx, lon_increment))
    y_coords = list(frange(miny, maxy, lat_increment))
    grid = []
    for x in x_coords:
        for y in y_coords:
            cell = box(x, y, x + lon_increment, y + lat_increment)
            if roi.intersects(cell).any():  # Keep the cell only if it touches the ROI
                grid.append(cell)
    grid_gdf = gpd.GeoDataFrame({'geometry': grid}, crs=roi.crs)
    print(f"Total cells: {len(grid_gdf)}")
    return grid_gdf


def frange(start, stop, step):
    while start < stop:
        yield start
        start += step


# 3. Download the sentinel data and create the datacubes
def download_satellite_images(geometry, start_date, end_date, connection, collection='SENTINEL2_L2A'):
    print(f"Downloading data for collection: {collection}")
    datacube = connection.load_collection(
        collection_id=collection,
        spatial_extent={
            "west": geometry.bounds[0],
            "south": geometry.bounds[1],
            "east": geometry.bounds[2],
            "north": geometry.bounds[3],
        },
        temporal_extent=[start_date, end_date],
        bands=["B04", "B08"],  # Red and near infrared, needed for the NDVI
        max_cloud_cover=20,
    )
    return datacube


# 4. Create a timelapse
def create_timelapse(datacube_path, output_path, scale=3):
    """Save one NDVI (vegetation index) frame per date, from -0.2 (black) to 0.9 (white), as a GIF."""
    with xr.open_dataset(datacube_path) as data:
        red = data["B04"].values.astype(float)
        nir = data["B08"].values.astype(float)
    total = nir + red
    ndvi = np.divide(nir - red, total, out=np.full_like(total, np.nan), where=total > 0)

    # Skip the dates on which the satellite covered less than half of the cell
    frames = [frame for frame in ndvi if np.isfinite(frame).mean() > 0.5]
    if not frames:
        print(f"No usable dates in {datacube_path}, skipping timelapse creation.")
        return
    grey = np.clip((np.nan_to_num(np.array(frames), nan=-0.2) + 0.2) / 1.1, 0, 1)
    images = (grey * 255).astype(np.uint8).repeat(scale, axis=1).repeat(scale, axis=2)
    imageio.mimsave(output_path, list(images), duration=500, loop=0)
    print(f"Timelapse with {len(images)} dates saved at {output_path}")


# 5. Main
def main(shapefile_path, start_date, end_date, output_folder, first_cell, num_cells):
    roi = load_shapefile(shapefile_path)
    grid = create_grid(roi)
    cells = grid.geometry.iloc[first_cell:first_cell + num_cells]

    connection = openeo.connect("https://openeo.dataspace.copernicus.eu")
    connection.authenticate_oidc()
    os.makedirs(output_folder, exist_ok=True)

    for i, cell in cells.items():
        print(f"Processing cell {i} of {len(grid)}, bounding box: {cell.bounds}")
        datacube_path = os.path.join(output_folder, f"cell_{i}.nc")
        try:
            download_satellite_images(cell, start_date, end_date, connection).download(datacube_path)
        except openeo.rest.OpenEoApiError as e:
            print(f"Download failed for cell {i}: {e}")
            continue
        create_timelapse(datacube_path, os.path.join(output_folder, f"timelapse_cell_{i}.gif"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download Sentinel-2 time series of the cells of a region.")
    parser.add_argument("--shapefile", default="shapefile_ua_donetsk/2021 HNO GCA_NGCA.shp")
    parser.add_argument("--start", default="2023-04-01", help="first date (YYYY-MM-DD)")
    parser.add_argument("--end", default="2023-10-01", help="last date (YYYY-MM-DD)")
    parser.add_argument("--output", default="output")
    # The whole region has thousands of cells, so only a few are downloaded at a time
    parser.add_argument("--first-cell", type=int, default=0)
    parser.add_argument("--num-cells", type=int, default=1)
    args = parser.parse_args()

    main(args.shapefile, args.start, args.end, args.output, args.first_cell, args.num_cells)
