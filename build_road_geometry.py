import json
import math
from collections import defaultdict
from heapq import heappush, heappop

import osmium
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PBF_FILE = "western-zone-260721.osm.pbf"

ROADS_FILE = "roads.csv"
CONNECTIONS_FILE = "connections.csv"
JUNCTIONS_FILE = "junctions.csv"

OUTPUT_FILE = "connection_geometry.csv"

# Maximum distance from a logical junction to an OSM node
# used as the endpoint of a connection.
MAX_JUNCTION_SNAP_METERS = 150.0


# ============================================================
# DISTANCE
# ============================================================

def haversine_m(lat1, lon1, lat2, lon2):

    r = 6371000.0

    p1 = math.radians(lat1)
    p2 = math.radians(lat2)

    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)

    a = (
        math.sin(dlat / 2.0) ** 2
        + math.cos(p1)
        * math.cos(p2)
        * math.sin(dlon / 2.0) ** 2
    )

    return 2.0 * r * math.atan2(
        math.sqrt(a),
        math.sqrt(1.0 - a)
    )


# ============================================================
# ROAD NAME NORMALIZATION
# ============================================================

def normalize_road_name(name):

    if not isinstance(name, str):
        return ""

    value = name.strip().lower()

    replacements = [
        "flyover",
        "underpass",
        "overbridge",
        "over bridge",
        "bridge",
        "ramp",
    ]

    for word in replacements:
        value = value.replace(word, " ")

    cleaned = []

    for char in value:

        if char.isalnum():
            cleaned.append(char)

        else:
            cleaned.append(" ")

    return " ".join(
        "".join(cleaned).split()
    )


# ============================================================
# LOAD DATA
# ============================================================

print("\n" + "=" * 70)
print("        BUILDING OSM ROAD GEOMETRY FOR ROUTING")
print("=" * 70)

roads = pd.read_csv(
    ROADS_FILE
)

connections = pd.read_csv(
    CONNECTIONS_FILE
)

junctions = pd.read_csv(
    JUNCTIONS_FILE
)


required_roads = {
    "r_id",
    "r_name"
}

required_connections = {
    "c_id",
    "r_id",
    "j_id1",
    "j_id2"
}

required_junctions = {
    "j_id",
    "j_lat",
    "j_lon"
}


missing = required_roads - set(roads.columns)

if missing:
    raise ValueError(
        f"roads.csv missing columns: {sorted(missing)}"
    )


missing = required_connections - set(connections.columns)

if missing:
    raise ValueError(
        f"connections.csv missing columns: {sorted(missing)}"
    )


missing = required_junctions - set(junctions.columns)

if missing:
    raise ValueError(
        f"junctions.csv missing columns: {sorted(missing)}"
    )


# ============================================================
# ROAD IDENTITIES
# ============================================================

road_name_to_ids = defaultdict(list)

for _, row in roads.iterrows():

    r_id = int(row["r_id"])

    normalized = normalize_road_name(
        row["r_name"]
    )

    if normalized:

        road_name_to_ids[
            normalized
        ].append(
            r_id
        )


# ============================================================
# OSM ROAD GRAPH
# ============================================================

#
# graph[r_id][node_id] = [
#     {
#         "node": next_node,
#         "length": metres
#     }
# ]
#
# node_locations[(r_id, node_id)] = (lat, lon)
#

graph = defaultdict(
    lambda: defaultdict(list)
)

node_locations = defaultdict(dict)

processed = 0
matched_ways = 0


class GeometryHandler(
    osmium.SimpleHandler
):

    def way(self, w):

        global processed
        global matched_ways

        processed += 1

        if processed % 10000 == 0:

            print(
                f"Processed {processed:,} OSM ways | "
                f"matched {matched_ways:,}"
            )

        highway = w.tags.get(
            "highway"
        )

        allowed_highways = {
            "motorway",
            "motorway_link",
            "trunk",
            "trunk_link",
            "primary",
            "primary_link",
            "secondary",
            "secondary_link",
        }

        if highway not in allowed_highways:
            return

        name = w.tags.get(
            "name"
        )

        if not name:
            return

        normalized = normalize_road_name(
            name
        )

        r_ids = road_name_to_ids.get(
            normalized
        )

        if not r_ids:
            return

        coords = []

        for node in w.nodes:

            if not node.location.valid():
                continue

            coords.append(
                (
                    int(node.ref),
                    float(node.location.lat),
                    float(node.location.lon)
                )
            )

        if len(coords) < 2:
            return

        matched_ways += 1

        #
        # The same normalized name can correspond to
        # multiple logical r_ids in roads.csv.
        #
        # Add the geometry to each matching logical road.
        #

        for r_id in r_ids:

            for node_id, lat, lon in coords:

                node_locations[
                    r_id
                ][node_id] = (
                    lat,
                    lon
                )

            for i in range(
                len(coords) - 1
            ):

                a_id, a_lat, a_lon = coords[i]
                b_id, b_lat, b_lon = coords[i + 1]

                length = haversine_m(
                    a_lat,
                    a_lon,
                    b_lat,
                    b_lon
                )

                graph[
                    r_id
                ][a_id].append({

                    "node": b_id,

                    "length": length
                })

                graph[
                    r_id
                ][b_id].append({

                    "node": a_id,

                    "length": length
                })


print("\nReading PBF geometry...")

handler = GeometryHandler()

handler.apply_file(
    PBF_FILE,
    locations=True
)

print(
    "Finished reading PBF."
)


# ============================================================
# JUNCTION LOOKUP
# ============================================================

junction_lookup = {}

for _, row in junctions.iterrows():

    junction_lookup[
        int(row["j_id"])
    ] = (
        float(row["j_lat"]),
        float(row["j_lon"])
    )


# ============================================================
# SNAP JUNCTION TO ROAD GRAPH
# ============================================================

def nearest_node(
    r_id,
    junction_id
):

    if r_id not in node_locations:
        return None

    if junction_id not in junction_lookup:
        return None

    lat, lon = junction_lookup[
        junction_id
    ]

    best_node = None
    best_distance = float(
        "inf"
    )

    for node_id, point in node_locations[
        r_id
    ].items():

        distance = haversine_m(
            lat,
            lon,
            point[0],
            point[1]
        )

        if distance < best_distance:

            best_distance = distance
            best_node = node_id

    if (
        best_node is None
        or best_distance > MAX_JUNCTION_SNAP_METERS
    ):

        return None

    return (
        best_node,
        best_distance
    )


# ============================================================
# OSM NODE SHORTEST PATH
# ============================================================

def shortest_geometry(
    r_id,
    start_node,
    end_node
):

    adjacency = graph[
        r_id
    ]

    if (
        start_node not in adjacency
        or end_node not in adjacency
    ):

        return None

    distances = {
        start_node: 0.0
    }

    previous = {}

    heap = [
        (
            0.0,
            start_node
        )
    ]

    visited = set()

    while heap:

        current_distance, current = heappop(
            heap
        )

        if current in visited:
            continue

        visited.add(current)

        if current == end_node:
            break

        for edge in adjacency.get(
            current,
            []
        ):

            nxt = edge["node"]

            new_distance = (
                current_distance
                + edge["length"]
            )

            if new_distance < distances.get(
                nxt,
                float("inf")
            ):

                distances[nxt] = (
                    new_distance
                )

                previous[nxt] = current

                heappush(
                    heap,
                    (
                        new_distance,
                        nxt
                    )
                )

    if end_node not in distances:
        return None

    node_path = []

    current = end_node

    while True:

        node_path.append(
            current
        )

        if current == start_node:
            break

        if current not in previous:
            return None

        current = previous[
            current
        ]

    node_path.reverse()

    coordinates = []

    for node_id in node_path:

        lat, lon = node_locations[
            r_id
        ][node_id]

        coordinates.append({

            "lat": lat,

            "lon": lon
        })

    return coordinates


# ============================================================
# BUILD GEOMETRY FOR EVERY CONNECTION
# ============================================================

rows = []

success = 0
failed = 0

print(
    "\nBuilding connection geometries..."
)

for index, row in connections.iterrows():

    c_id = int(
        row["c_id"]
    )

    r_id = int(
        row["r_id"]
    )

    j1 = int(
        row["j_id1"]
    )

    j2 = int(
        row["j_id2"]
    )

    #
    # Try the stored direction first.
    #

    start = nearest_node(
        r_id,
        j1
    )

    end = nearest_node(
        r_id,
        j2
    )

    coordinates = None

    if start and end:

        coordinates = shortest_geometry(
            r_id,
            start[0],
            end[0]
        )

        #
        # If the graph path is unexpectedly reversed,
        # try the opposite direction.
        #

        if coordinates is None:

            reverse = shortest_geometry(
                r_id,
                end[0],
                start[0]
            )

            if reverse:

                reverse.reverse()

                coordinates = reverse

    if coordinates and len(
        coordinates
    ) >= 2:

        success += 1

        rows.append({

            "c_id":
                c_id,

            "geometry":
                json.dumps(
                    coordinates,
                    separators=(
                        ",",
                        ":"
                    )
                )
        })

    else:

        failed += 1

        rows.append({

            "c_id":
                c_id,

            "geometry":
                "[]"
        })


    if (
        index + 1
    ) % 5000 == 0:

        print(
            f"Connections processed: "
            f"{index + 1:,} | "
            f"success: {success:,} | "
            f"failed: {failed:,}"
        )


# ============================================================
# SAVE
# ============================================================

geometry_df = pd.DataFrame(
    rows,
    columns=[
        "c_id",
        "geometry"
    ]
)

geometry_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("              GEOMETRY BUILD COMPLETE")
print("=" * 70)

print(
    f"Connections       : {len(connections):,}"
)

print(
    f"Geometry created  : {success:,}"
)

print(
    f"Geometry failed   : {failed:,}"
)

print(
    f"Success rate      : "
    f"{(success / max(len(connections), 1)) * 100:.2f}%"
)

print(
    f"\nSaved: {OUTPUT_FILE}"
)

print(
    "\nYour ML dataset and trained models were NOT changed."
)
