import pandas as pd
import folium

# =====================================================
# LOAD DATA
# =====================================================

route = pd.read_csv("optimal_route.csv")
junctions = pd.read_csv("junctions.csv")

# =====================================================
# GET ROUTE JUNCTIONS
# =====================================================

route_ids = []

# First junction
route_ids.append(int(route.iloc[0]["from"]))

# All destination junctions
for _, row in route.iterrows():
    route_ids.append(int(row["to"]))

# Remove duplicates while preserving order
route_ids = list(dict.fromkeys(route_ids))

# =====================================================
# GET COORDINATES
# =====================================================

route_junctions = junctions[
    junctions["j_id"].isin(route_ids)
].copy()

# Preserve actual route order
route_junctions["order"] = route_junctions["j_id"].map(
    {j: i for i, j in enumerate(route_ids)}
)

route_junctions = route_junctions.sort_values("order")

# =====================================================
# CREATE COORDINATE LIST
# =====================================================

coordinates = list(
    zip(
        route_junctions["j_lat"],
        route_junctions["j_lon"]
    )
)

# =====================================================
# MAP CENTER
# =====================================================

center_lat = route_junctions["j_lat"].mean()
center_lon = route_junctions["j_lon"].mean()

m = folium.Map(
    location=[center_lat, center_lon],
    zoom_start=12
)

# =====================================================
# DRAW ROUTE
# =====================================================

folium.PolyLine(
    coordinates,
    weight=6,
    opacity=0.8,
    tooltip="Optimal Route"
).add_to(m)

# =====================================================
# START MARKER
# =====================================================

start = route_junctions.iloc[0]

folium.Marker(
    [start["j_lat"], start["j_lon"]],
    popup=f"Start Junction: {int(start['j_id'])}",
    tooltip="START"
).add_to(m)

# =====================================================
# DESTINATION MARKER
# =====================================================

destination = route_junctions.iloc[-1]

folium.Marker(
    [destination["j_lat"], destination["j_lon"]],
    popup=f"Destination Junction: {int(destination['j_id'])}",
    tooltip="DESTINATION"
).add_to(m)

# =====================================================
# SAVE
# =====================================================

m.save("optimal_route_map.html")

print("Map created successfully.")
print("Open: optimal_route_map.html")