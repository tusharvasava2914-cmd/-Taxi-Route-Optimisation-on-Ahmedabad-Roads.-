import pandas as pd
import geopandas as gpd


# ============================================================
# CONFIGURATION
# ============================================================

LANDMARK_FILE = "landmarks_main.csv"
JUNCTION_FILE = "junctions_main.csv"

OUTPUT_FILE = "landmarks_with_junctions.csv"

MAX_DISTANCE_KM = 1.0


# ============================================================
# LOAD
# ============================================================

print("\nLoading files...")

landmarks = pd.read_csv(LANDMARK_FILE)
junctions = pd.read_csv(JUNCTION_FILE)

print("Landmarks :", len(landmarks))
print("Junctions :", len(junctions))


# ============================================================
# CHECK COLUMNS
# ============================================================

required_landmark_columns = [
    "landmark_id",
    "name",
    "latitude",
    "longitude",
    "type",
    "distance_km"
]

required_junction_columns = [
    "j_id",
    "j_lat",
    "j_lon"
]

for col in required_landmark_columns:

    if col not in landmarks.columns:
        raise ValueError(
            f"Missing landmark column: {col}"
        )


for col in required_junction_columns:

    if col not in junctions.columns:
        raise ValueError(
            f"Missing junction column: {col}"
        )


# ============================================================
# CREATE GEOMETRIES
# ============================================================

landmark_gdf = gpd.GeoDataFrame(
    landmarks.copy(),
    geometry=gpd.points_from_xy(
        landmarks["longitude"],
        landmarks["latitude"]
    ),
    crs="EPSG:4326"
)


junction_gdf = gpd.GeoDataFrame(
    junctions.copy(),
    geometry=gpd.points_from_xy(
        junctions["j_lon"],
        junctions["j_lat"]
    ),
    crs="EPSG:4326"
)


# ============================================================
# CONVERT TO METRIC CRS
# ============================================================

# Ahmedabad area → UTM Zone 43N

landmark_gdf = landmark_gdf.to_crs(
    "EPSG:32643"
)

junction_gdf = junction_gdf.to_crs(
    "EPSG:32643"
)


# ============================================================
# FIND NEAREST JUNCTION
# ============================================================

print("\nFinding nearest junctions...")

result = gpd.sjoin_nearest(
    landmark_gdf,
    junction_gdf[
        [
            "j_id",
            "geometry"
        ]
    ],
    how="left",
    distance_col="junction_distance_m"
)


# ============================================================
# KEEP ONLY LANDMARKS WITHIN 1 KM
# ============================================================

result = result[
    result["junction_distance_m"] <= (
        MAX_DISTANCE_KM * 1000
    )
].copy()


# ============================================================
# DISTANCE IN KM
# ============================================================

result["junction_distance_km"] = (
    result["junction_distance_m"] / 1000
).round(3)


# ============================================================
# REMOVE GEOMETRY
# ============================================================

result = pd.DataFrame(
    result.drop(
        columns=["geometry"],
        errors="ignore"
    )
)


# ============================================================
# FINAL COLUMNS
# ============================================================

final_columns = [
    "landmark_id",
    "osm_id",
    "name",
    "latitude",
    "longitude",
    "type",
    "distance_km",
    "j_id",
    "junction_distance_m",
    "junction_distance_km"
]

final_columns = [
    col
    for col in final_columns
    if col in result.columns
]

result = result[
    final_columns
].copy()


# ============================================================
# SORT
# ============================================================

result = result.sort_values(
    "junction_distance_m"
).reset_index(drop=True)


# ============================================================
# SAVE
# ============================================================

result.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print("\n==========================================")
print("LANDMARK → JUNCTION FILTER COMPLETE")
print("==========================================")

print(
    "Original landmarks :",
    len(landmarks)
)

print(
    "Within 1 km        :",
    len(result)
)

print(
    "Removed             :",
    len(landmarks) - len(result)
)

print(
    "\nMaximum distance    :",
    MAX_DISTANCE_KM,
    "km"
)

print(
    "Output              :",
    OUTPUT_FILE
)


# ============================================================
# CATEGORY SUMMARY
# ============================================================

print("\nLandmarks by type:")

print(
    result["type"].value_counts()
)


# ============================================================
# SAMPLE
# ============================================================

print("\nFirst 30 landmarks:")

print(
    result.head(30).to_string(
        index=False
    )
)