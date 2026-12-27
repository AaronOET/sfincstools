# Changelog

## 0.5.3

- **sfincsmsh**: `--bathy FILE` draws a bathymetry raster under the mesh, at its own resolution, with relief shading and a colour range that can be fitted to the view. The cells then start without a fill ("No fill: show the bathymetry"); coloured cells can be made transparent. Pointing at the map gives the level of the raster, also outside the active cells. The levels are stored in the page (steps of 1 cm), which still works offline; a raster of more than 12 million pixels around the model is averaged. Python API: `read_bathy()`.

## 0.5.2

- **sfincsmsh**: weirs and thin dams are also drawn on the cell faces that SFINCS puts them on (same rules as `sfincs_structures.f90`: faces between two cell centres crossed by the line, highest weir where they overlap, no weir where the crest is not above the bed of the face). Pointing at a face shows its crest level and discharge coefficient; a structure too short to see at the current zoom gets a diamond. The command prints the number of faces and the crest of every weir, and tells when one has no effect. "Structures on cell faces" switches them off.

## 0.5.1

- **sfmfd**: `--bathy FILE` gives the maximum flood depth at the resolution of a bathymetry raster (subgrid resolution): the depth of every raster pixel is the maximum water level of its cell minus the raster (`zsmax - bathymetry`). The figure, the statistics, `--raster` and `--csv` are then those of the pixels. Notes report where the raster differs from the bed level of the model, as in `sfani`. The default file name becomes `<model>_maxdepth_subgrid[_roi].png`. Python API: `extract(bathy=...)`.
- **sfani**, **sfmfd**: `--bathy` stopped with "needs rasterio" on Windows when another program on the PATH has its own `libexpat.dll`; fixed. The message now gives the reason.

## 0.5.0

- **sfani**: `--bathy FILE` shows the flooding at the resolution of a bathymetry raster (subgrid resolution): the depth of every raster pixel is the water level of its cell minus the raster (`zs - bathymetry`), and the flooded area is counted in pixels. Notes report where the raster differs from the bed level of the model (`zb`), and flooded cells without a flooded pixel. The default file name becomes `<model>_flood_subgrid[_aoi].gif` and the default `--dpi` is raised up to 200 to show the pixels. Python API: `read_flood(bathy=...)`, `read_bathy()`.
- **sfani**: with matplotlib versions that also draw animated images in the background, every frame showed the largest flood extent; fixed.

## 0.4.1

- **sfmsh** is renamed to **sfincsmsh** (command, module and `python -m sfincstools.sfincsmsh`); the old name is no longer available.

## 0.4.0

- Added **sfani**: animation of the flooding of a SFINCS run (GIF, or MP4 with ffmpeg) from the map output in `sfincs_map.nc`, in the style of `sfmfd` (depth classes on OpenStreetMap, depths below 0.3 m transparent), with the time and flooded area of every frame. `--aoi` shows only an area of interest from a shapefile or GeoJSON (`--outline` draws its outline); `--start` / `--end` / `--every` pick the frames. Python API: `main(argv)`, `read_flood()`, `animate()`.
- Added **sfmsh** (from `prototype/sfincs_mesh_viewer.py`): interactive viewer of the computational mesh as one self-contained HTML page that works offline. Regular grids (binary input) and quadtree grids, rotated or not; cells coloured by mask, subgrid bed levels, bed level, roughness or infiltration, with boundary points, discharge points, cross-sections, weirs, thin dams and observation points. Unlike the prototype, it looks for a model in the current folder (not the folder of the script), uses the `.inp` file it is given, and stops when several models are found instead of taking the first. Python API: `main(argv)`, `read_model()`, `write_html()`.
- **sfmfd**: the outline of the region of interest is no longer drawn by default; `--outline` draws it (`--no-clip` always does).
- **sfmfd**: `--roi`, `--roi-where`, `--roi-name` and `--roi-crs` are renamed to `--aoi`, `--aoi-where`, `--aoi-name` and `--aoi-crs`, as in `sfani`; the old names are no longer accepted. The default figure name (`<model>_maxdepth_roi.png`) and the Python API are unchanged.

## 0.3.0

- Added **sfmfd** (moved from the `modelvue` package): maximum flood depth of a SFINCS run (`hmax` or `zsmax - zb`) as a figure with depth classes on an OpenStreetMap basemap (`--no-basemap`), depths below 0.3 m transparent (`--transparent-below`, `--domain` for grey), coordinate tick marks right outside the region of interest, scale bar, north arrow and flooded area (PNG / PDF / JPG / SVG), a GeoTIFF / ESRI ASCII grid raster and CSV statistics. `--roi` extracts and shows only a region of interest from a shapefile or GeoJSON (`--roi-where` to pick features, statistics per feature, reprojection with pyproj, `--no-clip` for an outline on the whole domain). New dependency: `contextily`; optional: `pyproj` (extra `roi`). Python API: `main(argv)`, `extract()`, `plot()`, `write_raster()`, `write_csv()`, `show()`.

## 0.2.0

- Added **sfgen** (from `prototype/sfincsgen_gui_tk.py`): a tkinter GUI to build a `sfincs.inp`. One tab per parameter group (domain, time, numerics, physics, grid files, structures, infiltration, forcing, output, waves, other) with every keyword read by SFINCS (`sfincs_input.f90`); a checkbox per keyword writes it or leaves it out (optionally as a `#` comment). Loads / saves an `.xlsx` (one sheet per group) or loads an existing `.inp` (unknown keywords go to `other`, aliases such as `dtmapout` / `precipfile` land on their row). Preview / Generate check `tref` / `tstart` / `tstop`, can set `dtmaxout` to the full run, warn about missing input files, keywords active twice and keywords SFINCS does not read, and optionally write a `run_<name>.bat` (`run.bat` for `sfincs.inp`). Unlike the prototype, it works in the current folder (the prototype changed to the folder of the script, so `inp_prep.xlsx` is now looked for in the current folder), and takes an optional SOURCE (`.xlsx`, `.inp` or a model folder) to load at start and `--out-dir`. New dependencies: `pandas`, `openpyxl`. Python API: `main(argv)`, `build_parser()`, `parse_inp()`, `read_inp()`, `read_xlsx()`, `write_xlsx()`, `to_inp_text()`, `check_time()`, `check_files()`, `bat_text()`, `App`.
- Added **sfclr** (from `prototype/clean_sfincs_outputs.py`): removes the files generated by a SFINCS run (`sfincs_map.nc`, `sfincs_his.nc`, logs, `sfincs.*.rst` restart output, binary / ascii map and his output). Dry run by default (lists the files and sizes); `-y` / `--yes` deletes, `--move-to DIR` moves them instead (DIR relative to each model folder), `--post` also removes post-processing products (`sfincs_hmax*.tif` / `.png`, `sfincs_*animation*.gif`), `-r` / `--recursive` cleans every folder with a `*.inp` below MODEL_DIR. A file named in a `*.inp` (e.g. a restart file used as `rstfile`) is never removed. Unlike the prototype, MODEL_DIR defaults to the current folder (was the folder of the script), and `!` comments in `*.inp` are ignored. Python API: `main(argv)`, `build_parser()`, `find_generated()`, `model_dirs()`, `read_inp_references()`.

## 0.1.2

- **sfincstools**: `-h` / `--help` now lists the tools with a short description.
- **sfpgs**, **sfcfg**: `-h` now explains `MODEL_DIR` (folder with `sfincs.inp`, default: current folder). New Python API: `build_parser()` returns the tool's argument parser.

## 0.1.1

- Added the **sfincstools** command (also `python -m sfincstools`): `-v` / `--version` prints the package version; with no arguments it lists the available tools.

## 0.1.0

- First release of the `sfincstools` package, with two command-line tools:
- Added **sfpgs** (from `prototype/check_sfincs_progress.py`): checks the progress of a SFINCS run. Reads `sfincs.log` / `sfincs_log.txt` (percent complete, SFINCS's remaining-time estimate, errors, warnings, final summary) and the last time stamp in `sfincs_map.nc` / `sfincs_his.nc`, so the model time reached is shown too. Safe to run while SFINCS is running (output files are opened read-only, a locked file is skipped). `--watch SECONDS` refreshes until the run finishes or fails; `--stall MINUTES` (default 10) flags a run whose log has not changed for that long. Python API: `main(argv)`, `report()`, `read_log()`, `read_inp()`.
- Added **sfcfg** (from `prototype/show_sfincs_config.py`): displays the configuration of a SFINCS model. Lists `sfincs.inp` grouped by topic (Grid, Time, Numerics, Physics, Output, Other) with derived values (cells, grid size and extent, run length, number of map / his frames), every referenced input file (present / missing, size), and a summary of each file: active cells and mask values, subgrid table, bed level, infiltration, Manning, boundary points and `bzs` range, discharge points and `dis` range, drainage structures per type, weirs / thin dams, observation points, uniform precipitation total, and NetCDF forcing (dimensions, time range, variable min / mean / max, with a warning when it does not cover `tstart` .. `tstop`). `--plot` shows a map (bed level or mask, boundary, discharges, drainage, weirs, obs) with the forcing time series; `--save FILE.png` writes it to a file. Unlike the prototype, the precipitation total also works with NumPy 2 (`np.trapezoid`). Python API: `main(argv)`, `read_inp()`, `show_inp()`, `show_files()`, `show_details()`, `plot()`.
