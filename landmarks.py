from pyrosm import OSM
import pandas as pd
import geopandas as gpd
import math


# ============================================================
# CONFIGURATION
# ============================================================

PBF_FILE = "western-zone-260721.osm.pbf"

CENTER_LAT = 23.0225
CENTER_LON = 72.5714

RADIUS = 100  # km


# ============================================================
# 1. CALCULATE A BOUNDING BOX
# ============================================================

# Approximate conversion from km to degrees
lat_delta = RADIUS / 111.32

lon_delta = RADIUS / (
    111.32 * math.cos(math.radians(CENTER_LAT))
)

MIN_LAT = CENTER_LAT - lat_delta
MAX_LAT = CENTER_LAT + lat_delta

MIN_LON = CENTER_LON - lon_delta
MAX_LON = CENTER_LON + lon_delta

print("\nSearch area:")
print(f"Latitude : {MIN_LAT:.4f} to {MAX_LAT:.4f}")
print(f"Longitude: {MIN_LON:.4f} to {MAX_LON:.4f}")


# ============================================================
# 2. LOAD ONLY THE REQUIRED AREA FROM THE PBF
# ============================================================

print("\nLoading OSM data...")

osm = OSM(
    PBF_FILE,
    bounding_box=[
        MIN_LON,
        MIN_LAT,
        MAX_LON,
        MAX_LAT
    ],
    engine="out_of_core"
)


# ============================================================
# 3. IMPORTANT LANDMARK TYPES
# ============================================================

# Pyrosm combines these as an OR filter.
# We deliberately DO NOT include every shop/amenity.

landmark_filter = {

    # Education / public services / important facilities
    "amenity": [
        "college",
        "university",
        "school",
        "hospital",
        "clinic",
        "library",
        "theatre",
        "cinema",
        "arts_centre",
        "museum",
        "marketplace",
        "bus_station",
        "police",
        "fire_station",
        "courthouse",
        "townhall",
        "community_centre",
        "stadium"
    ],

    # Tourism
    "tourism": [
        "attraction",
        "museum",
        "gallery",
        "zoo",
        "theme_park",
        "viewpoint",
        "information"
    ],

    # Important leisure locations
    "leisure": [
        "stadium",
        "sports_centre",
        "park",
        "water_park",
        "garden"
    ],

    # Shopping - only major shopping locations
    "shop": [
        "mall",
        "department_store",
        "supermarket"
    ],

    # Major transport locations
    "public_transport": [
        "station",
        "terminal"
    ],

    "railway": [
        "station",
        "halt",
        "tram_stop"
    ],

    # Airport
    "aeroway": [
        "aerodrome",
        "terminal"
    ],

    # Important government locations
    "office": [
        "government"
    ]
}


# ============================================================
# 4. EXTRACT LANDMARKS
# ============================================================

print("\nExtracting landmarks...")

landmarks = osm.get_data_by_custom_criteria(
    custom_filter=landmark_filter,
    filter_type="keep",
    keep_nodes=True,
    keep_ways=True,
    keep_relations=True
)

print("Raw landmarks:", len(landmarks))


# ============================================================
# 5. KEEP ONLY NAMED LANDMARKS
# ============================================================

if "name" not in landmarks.columns:
    raise RuntimeError("OSM data does not contain a 'name' column.")

landmarks = landmarks[
    landmarks["name"].notna()
].copy()

landmarks["name"] = landmarks["name"].astype(str).str.strip()

landmarks = landmarks[
    landmarks["name"] != ""
].copy()

print("Named landmarks:", len(landmarks))


# ============================================================
# 6. CLASSIFY EACH LANDMARK
# ============================================================

def classify_landmark(row):

    # Education
    if row.get("amenity") in [
        "school",
        "college",
        "university"
    ]:
        return "Education"

    # Healthcare
    if row.get("amenity") in [
        "hospital",
        "clinic"
    ]:
        return "Healthcare"

    # Transport
    if (
        row.get("amenity") in ["bus_station"]
        or row.get("public_transport") in ["station", "terminal"]
        or row.get("railway") in ["station", "halt", "tram_stop"]
        or row.get("aeroway") in ["aerodrome", "terminal"]
    ):
        return "Transport"

    # Tourism
    if (
        row.get("tourism") in [
            "attraction",
            "museum",
            "gallery",
            "zoo",
            "theme_park",
            "viewpoint",
            "information"
        ]
    ):
        return "Tourism"

    # Shopping
    if row.get("shop") in [
        "mall",
        "department_store",
        "supermarket"
    ]:
        return "Shopping"

    # Leisure / sports
    if row.get("leisure") in [
        "stadium",
        "sports_centre",
        "park",
        "water_park",
        "garden"
    ]:
        return "Leisure"

    # Public services
    if row.get("amenity") in [
        "police",
        "fire_station",
        "courthouse",
        "townhall",
        "community_centre"
    ]:
        return "Public Service"

    # Government
    if row.get("office") == "government":
        return "Government"

    # Culture
    if row.get("amenity") in [
        "library",
        "theatre",
        "cinema",
        "arts_centre",
        "museum"
    ]:
        return "Culture"

    return "Other"


landmarks["type"] = landmarks.apply(
    classify_landmark,
    axis=1
)


# ============================================================
# 7. CREATE POINT GEOMETRIES
# ============================================================

# Some OSM landmarks are nodes, while others are polygons
# (e.g. malls, universities, stadiums).
#
# For the map we want one coordinate per landmark.
# Therefore polygons are converted to representative points.

landmarks = landmarks.copy()

landmarks["geometry"] = landmarks.geometry.representative_point()


# ============================================================
# 8. EXACT 100 KM RADIUS FILTER
# ============================================================

# Convert to a metric CRS.
# Ahmedabad is approximately within UTM Zone 43N.

landmarks = landmarks.set_crs(
    "EPSG:4326",
    allow_override=True
)

landmarks_metric = landmarks.to_crs(
    "EPSG:32643"
)

# Create the center point
center = gpd.GeoSeries(
    gpd.points_from_xy(
        [CENTER_LON],
        [CENTER_LAT]
    ),
    crs="EPSG:4326"
).to_crs("EPSG:32643").iloc[0]

# Distance in metres
landmarks_metric["distance_m"] = (
    landmarks_metric.geometry.distance(center)
)

# Keep only <= 100 km
landmarks_metric = landmarks_metric[
    landmarks_metric["distance_m"] <= RADIUS * 1000
].copy()

print(
    "Landmarks within",
    RADIUS,
    "km:",
    len(landmarks_metric)
)


# ============================================================
# 9. CONVERT BACK TO LAT/LON
# ============================================================

landmarks = landmarks_metric.to_crs(
    "EPSG:4326"
)

landmarks["longitude"] = landmarks.geometry.x
landmarks["latitude"] = landmarks.geometry.y

landmarks["distance_km"] = (
    landmarks_metric["distance_m"] / 1000
).round(2)


# ============================================================
# 10. OSM ID
# ============================================================

# Pyrosm normally stores the OSM element ID in the "id" column.

if "id" in landmarks.columns:

    landmarks["osm_id"] = landmarks["id"]

else:

    print(
        "WARNING: Could not find OSM 'id' column."
    )

    landmarks["osm_id"] = None


# ============================================================
# 11. REMOVE DUPLICATES
# ============================================================

# Prefer OSM ID as the unique identifier.

landmarks = landmarks.drop_duplicates(
    subset=["osm_id"]
)

# Remove duplicate names at exactly the same location.

landmarks = landmarks.drop_duplicates(
    subset=[
        "name",
        "latitude",
        "longitude"
    ]
)


# ============================================================
# 12. CREATE LANDMARK ID
# ============================================================

landmarks = landmarks.reset_index(drop=True)

landmarks["landmark_id"] = [
    f"L{i:04d}"
    for i in range(1, len(landmarks) + 1)
]


# ============================================================
# 13. FINAL DATASET
# ============================================================

final_columns = [
    "landmark_id",
    "osm_id",
    "name",
    "latitude",
    "longitude",
    "type",
    "distance_km"
]

final_columns = [
    col
    for col in final_columns
    if col in landmarks.columns
]

landmarks_final = landmarks[
    final_columns
].copy()


# ============================================================
# 14. SORT BY DISTANCE
# ============================================================

landmarks_final = landmarks_final.sort_values(
    "distance_km"
)


# ============================================================
# 15. SAVE
# ============================================================

OUTPUT_FILE = "landmarks.csv"

landmarks_final.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# 16. SUMMARY
# ============================================================

print("\n======================================")
print("LANDMARK EXTRACTION COMPLETE")
print("======================================")

print("Output file:", OUTPUT_FILE)
print("Total landmarks:", len(landmarks_final))

print("\nLandmarks by category:")
print(
    landmarks_final["type"]
    .value_counts()
)

print("\nFirst 20 landmarks:")
print(
    landmarks_final.head(20).to_string(
        index=False
    )
)