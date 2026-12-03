import pandas as pd
import folium

# =====================================================
# FILES
# =====================================================

JUNCTION_FILE = "junctions.csv"
CONNECTION_FILE = "connections.csv"

OUTPUT_FILE = "connections_map.html"

# Ahmedabad center
CENTER_LAT = 23.0225
CENTER_LON = 72.5714


# =====================================================
# LOAD DATA
# =====================================================

junctions = pd.read_csv(JUNCTION_FILE)
connections = pd.read_csv(CONNECTION_FILE)

print("Junctions:", len(junctions))
print("Connections:", len(connections))


# =====================================================
# CREATE LOOKUP
# =====================================================

junction_lookup = {}

for _, row in junctions.iterrows():

    junction_lookup[int(row["j_id"])] = {
        "lat": float(row["j_lat"]),
        "lon": float(row["j_lon"]),
        "name": str(row["j_name"])
    }


# =====================================================
# CREATE MAP
# =====================================================

m = folium.Map(
    location=[
        CENTER_LAT,
        CENTER_LON
    ],
    zoom_start=11,
    tiles="OpenStreetMap"
)


# =====================================================
# ADD CONNECTIONS
# =====================================================

valid_connections = 0

for _, row in connections.iterrows():

    j1 = int(row["j_id1"])
    j2 = int(row["j_id2"])

    if (
        j1 not in junction_lookup
        or j2 not in junction_lookup
    ):
        continue

    p1 = junction_lookup[j1]
    p2 = junction_lookup[j2]

    length = float(
        row["length_m"]
    )

    r_id = int(
        row["r_id"]
    )

    # Popup information
    popup = f"""
    <b>Connection:</b> {int(row['c_id'])}<br>
    <b>Road ID:</b> {r_id}<br>
    <b>Junction 1:</b> {j1} - {p1['name']}<br>
    <b>Junction 2:</b> {j2} - {p2['name']}<br>
    <b>Length:</b> {length:.1f} m
    """

    folium.PolyLine(
        locations=[
            [p1["lat"], p1["lon"]],
            [p2["lat"], p2["lon"]]
        ],
        weight=4,
        opacity=0.8,
        popup=folium.Popup(
            popup,
            max_width=400
        ),
        tooltip=f"Connection {int(row['c_id'])} | {length:.0f} m"
    ).add_to(m)

    valid_connections += 1


# =====================================================
# ADD JUNCTIONS
# =====================================================

for _, row in junctions.iterrows():

    j_id = int(
        row["j_id"]
    )

    lat = float(
        row["j_lat"]
    )

    lon = float(
        row["j_lon"]
    )

    name = str(
        row["j_name"]
    )

    folium.CircleMarker(
        location=[
            lat,
            lon
        ],
        radius=4,
        weight=1,
        fill=True,
        popup=folium.Popup(
            f"""
            <b>Junction:</b> {j_id}<br>
            <b>Roads:</b> {name}<br>
            <b>Latitude:</b> {lat}<br>
            <b>Longitude:</b> {lon}
            """,
            max_width=400
        ),
        tooltip=f"J{j_id}: {name}"
    ).add_to(m)


# =====================================================
# SAVE
# =====================================================

m.save(
    OUTPUT_FILE
)

print("--------------------------------")
print(
    "Mapped connections:",
    valid_connections
)
print(
    "Mapped junctions:",
    len(junctions)
)
print(
    "Saved:",
    OUTPUT_FILE
)
print("--------------------------------")