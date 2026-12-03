import pandas as pd

# ============================================================
# FILES
# ============================================================

ROADS_FILE = "roads_main.csv"
JUNCTIONS_FILE = "junctions_main.csv"
CONNECTIONS_FILE = "connections_main.csv"
TRAFFIC_FILE = "traffic_main.csv"
LANDMARKS_FILE = "landmarks_with_junctions.csv"

# ============================================================
# LOAD
# ============================================================

roads = pd.read_csv(ROADS_FILE)
junctions = pd.read_csv(JUNCTIONS_FILE)
connections = pd.read_csv(CONNECTIONS_FILE)
traffic = pd.read_csv(TRAFFIC_FILE)
landmarks = pd.read_csv(LANDMARKS_FILE)

print("=" * 70)
print("DATASET VALIDATION")
print("=" * 70)

errors = 0


def check(condition, message):
    global errors
    if condition:
        print(f"[PASS] {message}")
    else:
        print(f"[FAIL] {message}")
        errors += 1


# ============================================================
# BASIC COUNTS
# ============================================================

print("\n--- Dataset Sizes ---")

print("Roads       :", len(roads))
print("Junctions   :", len(junctions))
print("Connections :", len(connections))
print("Traffic     :", len(traffic))
print("Landmarks   :", len(landmarks))


# ============================================================
# PRIMARY KEY UNIQUENESS
# ============================================================

print("\n--- Duplicate IDs ---")

check(roads["r_id"].is_unique,
      "Road IDs are unique")

check(junctions["j_id"].is_unique,
      "Junction IDs are unique")

check(connections["c_id"].is_unique,
      "Connection IDs are unique")

check(traffic["t_id"].is_unique,
      "Traffic IDs are unique")

check(landmarks["landmark_id"].is_unique,
      "Landmark IDs are unique")


# ============================================================
# NULL VALUES
# ============================================================

print("\n--- Missing Values ---")

for name, df in [
    ("Roads", roads),
    ("Junctions", junctions),
    ("Connections", connections),
    ("Traffic", traffic),
    ("Landmarks", landmarks),
]:

    missing = df.isna().sum().sum()

    check(
        missing == 0,
        f"{name}: no missing values ({missing})"
    )


# ============================================================
# FOREIGN KEYS
# ============================================================

print("\n--- Foreign Keys ---")

road_ids = set(roads["r_id"])
junction_ids = set(junctions["j_id"])
connection_ids = set(connections["c_id"])

check(
    connections["r_id"].isin(road_ids).all(),
    "Every connection references a valid road"
)

check(
    connections["j_id1"].isin(junction_ids).all(),
    "Every j_id1 exists"
)

check(
    connections["j_id2"].isin(junction_ids).all(),
    "Every j_id2 exists"
)

check(
    traffic["c_id"].isin(connection_ids).all(),
    "Every traffic row references a valid connection"
)

check(
    landmarks["j_id"].isin(junction_ids).all(),
    "Every landmark references a valid junction"
)


# ============================================================
# SELF CONNECTIONS
# ============================================================

print("\n--- Connections ---")

check(
    (connections["j_id1"] != connections["j_id2"]).all(),
    "No self connections"
)

duplicate_connections = (
    connections
    .assign(
        a=connections[["j_id1","j_id2"]].min(axis=1),
        b=connections[["j_id1","j_id2"]].max(axis=1)
    )
    .duplicated(
        subset=["r_id","a","b"]
    )
    .sum()
)

check(
    duplicate_connections == 0,
    f"No duplicate connections ({duplicate_connections})"
)


# ============================================================
# ROAD LENGTHS
# ============================================================

print("\n--- Length ---")

check(
    (connections["length_m"] > 0).all(),
    "All road lengths > 0"
)


# ============================================================
# TRAFFIC
# ============================================================

print("\n--- Traffic ---")

check(
    traffic["traffic"].between(0,10).all(),
    "Traffic values between 0 and 10"
)

check(
    (traffic["duration_sec"] > 0).all(),
    "Travel duration > 0"
)


# ============================================================
# COORDINATES
# ============================================================

print("\n--- Coordinates ---")

check(
    junctions["j_lat"].between(-90,90).all(),
    "Junction latitude valid"
)

check(
    junctions["j_lon"].between(-180,180).all(),
    "Junction longitude valid"
)

check(
    landmarks["latitude"].between(-90,90).all(),
    "Landmark latitude valid"
)

check(
    landmarks["longitude"].between(-180,180).all(),
    "Landmark longitude valid"
)


# ============================================================
# LANDMARK DISTANCE
# ============================================================

print("\n--- Landmark Links ---")

check(
    (landmarks["junction_distance_km"] <= 1).all(),
    "All landmarks within 1 km of a junction"
)


# ============================================================
# NETWORK STATISTICS
# ============================================================

print("\n--- Statistics ---")

print(
    "Average road length:",
    round(connections["length_m"].mean(),2),
    "m"
)

print(
    "Maximum road length:",
    round(connections["length_m"].max(),2),
    "m"
)

print(
    "Average traffic:",
    round(traffic["traffic"].mean(),2)
)

print(
    "Average duration:",
    round(traffic["duration_sec"].mean(),2),
    "sec"
)

print(
    "Landmark categories:"
)

print(
    landmarks["type"].value_counts()
)


# ============================================================
# FINAL RESULT
# ============================================================

print("\n" + "="*70)

if errors == 0:
    print("✓ DATASET VALIDATION PASSED")
else:
    print(f"✗ DATASET VALIDATION FAILED ({errors} errors)")

print("="*70)