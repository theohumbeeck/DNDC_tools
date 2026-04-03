from pathlib import Path
import pandas as pd
import numpy as np

#------------------------------
# USER-SPECIFIED INPUT FILE PATH
#------------------------------
input_path = r"C:\Users\thumbe\OneDrive - McGill University\Data\DNDC_data\Saskatchewan\Swift_Current\Climate"

# -----------------------------
# Settings
# -----------------------------
input_folder = Path(input_path)
output_folder = input_folder / "daily_dndc"
output_folder.mkdir(exist_ok = True)

file_pattern = "en_climate_hourly_*_P1H.csv"

# Specify the maximum amount of missing data hours we use to interpolate for temp / RH / wind
small_gap_hours = 6 # here, we interpolate only if the gap is < 24 hours

# -----------------------------
# Read and combine all hourly files
# -----------------------------
files = sorted(input_folder.glob(file_pattern))
if not files:
    raise FileNotFoundError(f"No files found matching: {file_pattern}") # error control

dfs = []
for f in files:
    # Read in .csv files one by one. Interpret "M" or actual missing data s NA values
    df = pd.read_csv(f, na_values = ["M", "", " "])

    # Select only the weather variables we need for DNDC
    df = df[[
        "Date/Time (LST)",
        "Temp (°C)",
        "Rel Hum (%)",
        "Precip. Amount (mm)",
        "Wind Spd (km/h)"
    ]].copy()

    # Rename columns
    df.columns = ["datetime", "temp", "rh", "precip_mm", "wind_kmh"]
    # Convert to pandas DateTime format
    df["datetime"] = pd.to_datetime(df["datetime"], errors = "coerce")
    # Append all the month-specific dataframes into one (so create one "long" dataframe for each year)
    dfs.append(df)

# Concatenate all year-specific dataframes into a long one that contains all the hourly data
hourly = (
    pd.concat(dfs, ignore_index = True)
    .dropna(subset = ["datetime"])
    .drop_duplicates(subset = "datetime")
    .sort_values("datetime")
    .set_index("datetime")
)

# -----------------------------
# Build complete hourly timeline
# -----------------------------

# Create a full index just to make sure we're not missing any rows
full_index = pd.date_range(hourly.index.min(), hourly.index.max(), freq = "h")
# Forces dataframe to match the fully indexed "timeline"
hourly = hourly.reindex(full_index)

# -----------------------------
# Fill TEMP / RH / WIND
# If gap is smaller than small_gap_hours, interpolate
# Otherwise, use climatology for larger gaps
# -----------------------------

# We interpolate if there is any missing data for temperature, humidity, and windspeed (and the gap is < small_gap_hours)
for col in ["temp", "rh", "wind_kmh"]:
    hourly[col] = hourly[col].interpolate(
        method = "time",
        limit = small_gap_hours,
        limit_direction = "both"
    )

# Make an index fo hour/day/month so it's easier to fill in large gaps (> small_gap_hours with climatological means)
hourly["month"] = hourly.index.month
hourly["day"] = hourly.index.day
hourly["hour"] = hourly.index.hour

# Fill in the data with climatological means
for col in ["temp", "rh", "wind_kmh"]:
    # If we have mean data for the same month, day, and hour but in other years
    clim_mdh = hourly.groupby(["month", "day", "hour"])[col].transform("mean")
    hourly[col] = hourly[col].fillna(clim_mdh)

    # If we don't have the mean data for this specific day in other years, just use month and hour mean
    clim_mh = hourly.groupby(["month", "hour"])[col].transform("mean")
    hourly[col] = hourly[col].fillna(clim_mh)

    # As a last resort, we use the global mean
    hourly[col] = hourly[col].fillna(hourly[col].mean())

# -----------------------------
# Fill PRECIPITATION
# For small gaps, set to 0 (more reliable than interpolation)
# Otherwise for larger gaps, use climatological means
# fallback -> 0
# -----------------------------

# Creates a boolean series of missing data
is_missing = hourly["precip_mm"].isna()
# We then cumulate the "True" bool values, which helps us compute the size of the gaps
# (this is different to above because we can't use interpolation)
group = (is_missing != is_missing.shift()).cumsum()

# Now if the gap is small, we can just set to 0
for _, idx in hourly[is_missing].groupby(group).groups.items():
    idx = list(idx)
    if len(idx) <= small_gap_hours:
        hourly.loc[idx, "precip_mm"] = 0.0

# Otherwise, use climatology.
# If we have mean data for the same month, day, and hour but in other years
clim_precip_mdh = hourly.groupby(["month", "day", "hour"])["precip_mm"].transform("mean")
hourly["precip_mm"] = hourly["precip_mm"].fillna(clim_precip_mdh)

# Otherwise, use the mean for this hour in the same month
clim_precip_mh = hourly.groupby(["month", "hour"])["precip_mm"].transform("mean")
hourly["precip_mm"] = hourly["precip_mm"].fillna(clim_precip_mh)

# Otherwise, use global mean
hourly["precip_mm"] = hourly["precip_mm"].fillna(0.0)

# -----------------------------
# Unit conversions for DNDC
# -----------------------------
hourly["precip_cm"] = hourly["precip_mm"] / 10.0
hourly["wind_ms"] = hourly["wind_kmh"] / 3.6

# -----------------------------
# Daily aggregation
# -----------------------------
# Recreate an index that is based on the daily timestamps
daily = pd.DataFrame(index = hourly.resample("D").mean().index)
# Extract Jday
daily["Julian Day"] = daily.index.dayofyear
# Extract max temperature for each day
daily["Maximum Daily Temperature (Celsius)"] = hourly["temp"].resample("D").max().values
# Extract min temperature for each day
daily["Minimum Daily Temperature (Celsius)"] = hourly["temp"].resample("D").min().values
# Compute mean precipitation for each day
daily["Daily Precipitation (cm)"] = hourly["precip_cm"].resample("D").sum().values
# Compute mean wind speed for each day
daily["Wind Speed (m/s)"] = hourly["wind_ms"].resample("D").mean().values
# Compute mean humidity for each day
daily["Humidity (%)"] = hourly["rh"].resample("D").mean().values
# Extract the year (used later to separate into year-specific files)
daily["Year"] = daily.index.year

# -----------------------------
# Save one .txt file per year (no header, tab-delimited for DNDC)
# -----------------------------
for year, df_year in daily.groupby("Year"):
    out = df_year[[
        "Julian Day",
        "Maximum Daily Temperature (Celsius)",
        "Minimum Daily Temperature (Celsius)",
        "Daily Precipitation (cm)",
        "Wind Speed (m/s)",
        "Humidity (%)"
    ]]

    out.to_csv(
        output_folder / f"DNDC_daily_climate_{year}.txt",
        sep = "\t",
        index = False,
        header = False,
        float_format = "%.2f"
    )

print(f"Done. Output written to: {output_folder}")