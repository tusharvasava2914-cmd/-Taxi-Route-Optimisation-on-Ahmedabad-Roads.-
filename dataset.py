import osmium
import pandas as pd
import math
import random
import re
import csv
from datetime import datetime, timedelta
from collections import defaultdict, deque

# ============================================================
# CONFIGURATION
# ============================================================

PBF_FILE = "western-zone-260721.osm.pbf"

CENTER_LAT = 23.0225
CENTER_LON = 72.5714
RADIUS_KM = 100

# Only these main OSM highway classes are considered "major". Link/ramp roads are excluded.
# Main major roads only.
# Link/ramp roads are intentionally excluded.
MAJOR_HIGHWAYS = {
    "motorway",
    "trunk",
    "primary",
    "secondary",
}

# Remove logical junction duplicates when they:
# 1. use exactly the same logical road-name combination, and
# 2. are within this distance.
MERGE_DISTANCE_METERS = 50

# Ignore tiny junction-to-junction pieces.
MIN_CONNECTION_LENGTH_METERS = 20

# Traffic generation
START_DATE = datetime(2026, 1, 1)
NUM_WEEKS = 1
SAMPLES_PER_HOUR = 1

ROAD_OUTPUT = "roads.csv"
JUNCTION_OUTPUT = "junctions.csv"
CONNECTION_OUTPUT = "connections.csv"
TRAFFIC_OUTPUT = "traffic.csv"
MERGED_OUTPUT = "merged_dataset.csv"
ML_OUTPUT = "ml_dataset.csv"


# ============================================================
# BASIC UTILITIES
# ============================================================

def haversine_m(lat1, lon1, lat2, lon2):
    """Distance between two coordinates in metres."""
    r = 6371000.0

    p1 = math.radians(lat1)
    p2 = math.radians(lat2)

    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(p1)
        * math.cos(p2)
        * math.sin(dlon / 2) ** 2
    )

    return 2 * r * math.atan2(
        math.sqrt(a),
        math.sqrt(1 - a)
    )


def normalize_road_name(name):
    """
    Convert OSM names into a logical road identity.

    OSM way ID is NOT used as road identity.

    Example:
        "S.G. Highway"
        "S.G Highway"
        "S.G. Highway Flyover"

    are normalized as closely as possible.
    """
    if not isinstance(name, str):
        return ""

    name = name.strip().lower()

    # Remove common structural suffixes that should not create
    # a completely different logical road in this project.
    name = re.sub(
        r"\b(flyover|underpass|overbridge|over bridge|bridge|ramp)\b",
        "",
        name,
    )

    # Keep letters/numbers and normalize punctuation to spaces.
    name = re.sub(r"[^a-z0-9]+", " ", name)

    return " ".join(name.split())


def point_inside_radius(lat, lon):
    return (
        haversine_m(
            CENTER_LAT,
            CENTER_LON,
            lat,
            lon
        )
        <= RADIUS_KM * 1000
    )


# ============================================================
# STEP 1 — EXTRACT MAJOR + NAMED ROADS
# ============================================================

def extract_roads():
    print("\n" + "=" * 60)
    print("STEP 1/5 — EXTRACTING ALL MAJOR ROADS")
    print("=" * 60)

    road_ways = {}

    class RoadHandler(osmium.SimpleHandler):

        def way(self, w):
            highway = w.tags.get("highway")

            # Keep ALL major road types.
            if highway not in MAJOR_HIGHWAYS:
                return

            # Keep the way if at least one node is inside the
            # project radius.
            inside = False

            for node in w.nodes:
                if not node.location.valid():
                    continue

                if point_inside_radius(
                    node.location.lat,
                    node.location.lon
                ):
                    inside = True
                    break

            if not inside:
                return

            # Named road -> logical identity from name.
            name = w.tags.get("name", "").strip()
            ref = w.tags.get("ref", "").strip()

            if name:
                identity = normalize_road_name(name)
                display_name = name

            elif ref:
                # Some major roads have no name but do have an
                # official road reference such as SH 17.
                identity = normalize_road_name(ref)

                if not identity:
                    identity = f"unnamed_ref_{w.id}"

                display_name = ref

            else:
                # Still keep unnamed major roads.
                # They receive a stable generated name because
                # roads.csv requires r_name.
                identity = f"unnamed_major_{w.id}"
                display_name = f"Unnamed Major Road {w.id}"

            road_ways[w.id] = {
                "identity": identity,
                "name": display_name,
                "type": highway,
                "named": bool(name or ref),
            }

    print("Reading PBF...")

    handler = RoadHandler()
    handler.apply_file(PBF_FILE, locations=True)

    print("Finished reading PBF.")

    # One logical row per road identity.
    #
    # Named roads with multiple OSM way IDs are grouped.
    # Completely unnamed OSM ways remain separate because
    # there is no reliable name by which to merge them.
    logical_roads = {}

    for info in road_ways.values():

        identity = info["identity"]

        if identity not in logical_roads:
            logical_roads[identity] = {
                "r_name": info["name"],
                "r_type": info["type"],
                "osm_way_count": 0,
                "named": info["named"],
            }

        logical_roads[identity]["osm_way_count"] += 1

        priority = {
            "motorway": 7,
            "motorway_link": 6,
            "trunk": 5,
            "trunk_link": 4,
            "primary": 3,
            "primary_link": 2,
            "secondary": 1,
            "secondary_link": 0,
        }

        if priority.get(
            info["type"], 0
        ) > priority.get(
            logical_roads[identity]["r_type"], 0
        ):
            logical_roads[identity]["r_type"] = info["type"]

    identities = sorted(logical_roads)

    identity_to_rid = {
        identity: i + 1
        for i, identity in enumerate(identities)
    }

    rows = []

    for identity in identities:

        item = logical_roads[identity]

        rows.append({
            "r_id": identity_to_rid[identity],
            "r_name": item["r_name"],
            "r_type": item["r_type"],
            "osm_way_count": item["osm_way_count"],
        })

    road_df = pd.DataFrame(
        rows,
        columns=[
            "r_id",
            "r_name",
            "r_type",
            "osm_way_count",
        ],
    )

    road_df.to_csv(
        ROAD_OUTPUT,
        index=False
    )

    named_count = sum(
        1
        for x in road_ways.values()
        if x["named"]
    )

    unnamed_count = (
        len(road_ways) - named_count
    )

    print("--------------------------------------------")
    print("Major OSM ways      :", len(road_ways))
    print("  Named/ref ways    :", named_count)
    print("  Unnamed ways      :", unnamed_count)
    print("Logical roads       :", len(road_df))
    print("Saved               :", ROAD_OUTPUT)
    print("--------------------------------------------")

    return (
        road_df,
        road_ways,
        identity_to_rid,
    )


# ============================================================
# STEP 2 — BUILD NODE NETWORK AND JUNCTIONS
# ============================================================

def build_network(
    road_df,
    road_ways,
    identity_to_rid,
):
    print("\n" + "=" * 60)
    print("STEP 2/5 — BUILDING ROAD-NODE TABLE + JUNCTIONS")
    print("=" * 60)

    # ---------------------------------------------------------
    # 1. Read the road IDs from roads.csv.
    #
    # road_ways maps OSM way IDs -> logical road identity.
    # Convert that identity to the final r_id.
    # ---------------------------------------------------------

    osm_way_to_rid = {}

    for osm_way_id, info in road_ways.items():

        identity = info["identity"]

        r_id = identity_to_rid.get(identity)

        if r_id is not None:
            osm_way_to_rid[osm_way_id] = int(r_id)

    # ---------------------------------------------------------
    # 2. Read the PBF and create a temporary road-node table.
    #
    # This is deliberately simple:
    #
    # r_id | node_id
    #
    # Every OSM node belonging to a road is recorded.
    # ---------------------------------------------------------

    road_node_rows = []

    node_locations = {}

    class RoadNodeHandler(osmium.SimpleHandler):

        def way(self, w):

            r_id = osm_way_to_rid.get(w.id)

            if r_id is None:
                return

            nodes = []

            for node in w.nodes:

                if not node.location.valid():
                    continue

                node_id = int(node.ref)

                nodes.append(node_id)

                node_locations[node_id] = (
                    float(node.location.lat),
                    float(node.location.lon),
                )

            # Remove repeated node IDs inside the same way.
            seen_nodes = set()

            for node_id in nodes:

                if node_id in seen_nodes:
                    continue

                seen_nodes.add(node_id)

                road_node_rows.append({
                    "r_id": r_id,
                    "node_id": node_id,
                })

    print("Reading PBF for road-node table...")

    handler = RoadNodeHandler()

    handler.apply_file(
        PBF_FILE,
        locations=True
    )

    print("Finished reading PBF.")

    road_node_df = pd.DataFrame(
        road_node_rows,
        columns=[
            "r_id",
            "node_id",
        ],
    )

    # Remove exact duplicate r_id/node_id pairs.
    road_node_df = (
        road_node_df
        .drop_duplicates(
            subset=[
                "r_id",
                "node_id",
            ]
        )
        .reset_index(drop=True)
    )

    print("--------------------------------------------")
    print(
        "Road-node rows       :",
        len(road_node_df)
    )
    print(
        "Unique road IDs      :",
        road_node_df["r_id"].nunique()
    )
    print(
        "Unique OSM nodes     :",
        road_node_df["node_id"].nunique()
    )
    print("--------------------------------------------")

    # ---------------------------------------------------------
    # 3. Find raw junction nodes.
    #
    # Group by node_id.
    #
    # If a node belongs to 2 OR MORE DIFFERENT road IDs,
    # it is a junction.
    # ---------------------------------------------------------

    node_road_groups = (
        road_node_df
        .groupby("node_id")["r_id"]
        .apply(
            lambda x: tuple(
                sorted(
                    set(
                        int(v)
                        for v in x
                    )
                )
            )
        )
    )

    raw_junctions = []

    for node_id, road_ids in node_road_groups.items():

        if len(road_ids) < 2:
            continue

        location = node_locations.get(
            int(node_id)
        )

        if location is None:
            continue

        raw_junctions.append({
            "node_id": int(node_id),
            "road_ids": tuple(road_ids),
            "lat": location[0],
            "lon": location[1],
        })

    print(
        "Raw junction nodes   :",
        len(raw_junctions)
    )

    # ---------------------------------------------------------
    # 4. Merge junctions that:
    #
    #    - have EXACTLY the same road-ID combination
    #    - are within 50 metres
    #
    # We do NOT merge different road combinations.
    #
    # We retain ALL original OSM node IDs for map usage.
    # ---------------------------------------------------------

    MERGE_DISTANCE_METERS = 50

    groups = defaultdict(list)

    for junction in raw_junctions:

        groups[
            junction["road_ids"]
        ].append(junction)

    merged_junctions = []

    for road_ids, candidates in groups.items():

        visited = set()

        for i in range(len(candidates)):

            if i in visited:
                continue

            queue = [i]
            visited.add(i)

            component = []

            while queue:

                current = queue.pop()

                component.append(
                    candidates[current]
                )

                a = candidates[current]

                for j in range(len(candidates)):

                    if j in visited:
                        continue

                    b = candidates[j]

                    distance = haversine_m(
                        a["lat"],
                        a["lon"],
                        b["lat"],
                        b["lon"],
                    )

                    if (
                        distance
                        <= MERGE_DISTANCE_METERS
                    ):
                        visited.add(j)
                        queue.append(j)

            merged_junctions.append(
                component
            )

    # ---------------------------------------------------------
    # 5. Create junctions.csv.
    #
    # j_id is the logical junction ID.
    #
    # osm_node_ids contains the original node IDs so the map
    # can use the actual OSM coordinates.
    #
    # osm_node_id is retained as the primary/representative
    # node for compatibility with the existing schema.
    # ---------------------------------------------------------

    junction_rows = []

    node_to_junction = {}

    for j_id, component in enumerate(
        merged_junctions,
        start=1
    ):

        road_ids = component[0][
            "road_ids"
        ]

        node_ids = [
            item["node_id"]
            for item in component
        ]

        # Use the first actual OSM node as the
        # representative coordinate.
        representative = component[0]

        names = []

        for r_id in road_ids:

            matches = road_df[
                road_df["r_id"] == r_id
            ]

            if not matches.empty:

                name = str(
                    matches.iloc[0]["r_name"]
                )

                if name:
                    names.append(name)

        if names:

            j_name = " / ".join(
                names
            )

        else:

            j_name = (
                "Major Road Junction"
            )

        for node_id in node_ids:

            node_to_junction[
                node_id
            ] = j_id

        junction_rows.append({
            "j_id": j_id,
            "osm_node_id":
                representative["node_id"],
            "osm_node_ids":
                "|".join(
                    str(x)
                    for x in node_ids
                ),
            "road_ids":
                "|".join(
                    str(x)
                    for x in road_ids
                ),
            "j_name": j_name,
            "j_lat": representative["lat"],
            "j_lon": representative["lon"],
        })

    junction_df = pd.DataFrame(
        junction_rows,
        columns=[
            "j_id",
            "osm_node_id",
            "osm_node_ids",
            "road_ids",
            "j_name",
            "j_lat",
            "j_lon",
        ],
    )

    junction_df.to_csv(
        JUNCTION_OUTPUT,
        index=False
    )

    print("--------------------------------------------")
    print(
        "Raw junction nodes   :",
        len(raw_junctions)
    )
    print(
        "Logical junctions    :",
        len(junction_df)
    )
    print(
        "Merged junctions     :",
        len(raw_junctions)
        - len(junction_df)
    )
    print(
        "Merge distance       :",
        MERGE_DISTANCE_METERS,
        "m"
    )
    print(
        "Saved                :",
        JUNCTION_OUTPUT
    )
    print("--------------------------------------------")

    # Return the road-node table too, because it is the basis
    # of the junction logic and is useful for debugging.
    return (
        road_node_df,
        node_locations,
        node_to_junction,
    )


# ============================================================
# STEP 3 — CREATE CONNECTIONS
# ============================================================
def create_connections(
    road_df,
    road_ways,
    identity_to_rid,
    road_node_df,
    node_locations,
    node_to_junction,
):
    print("\n" + "=" * 60)
    print("STEP 3/5 — CREATING CONNECTIONS FROM ROADS + JUNCTIONS")
    print("=" * 60)

    # =========================================================
    # 1. READ JUNCTIONS.CSV
    #
    # Each junction already knows which logical roads it
    # belongs to through the road_ids column.
    # =========================================================

    junction_df = pd.read_csv(
        JUNCTION_OUTPUT
    )

    # ---------------------------------------------------------
    # r_id -> set of junction IDs
    # ---------------------------------------------------------

    road_junctions = defaultdict(set)

    for _, row in junction_df.iterrows():

        j_id = int(row["j_id"])

        road_ids_text = str(
            row["road_ids"]
        )

        if not road_ids_text.strip():
            continue

        for value in road_ids_text.split("|"):

            value = value.strip()

            if not value:
                continue

            try:
                r_id = int(value)
            except ValueError:
                continue

            road_junctions[r_id].add(
                j_id
            )

    print(
        "Roads with junctions :",
        len(road_junctions)
    )

    print(
        "Junction memberships :",
        sum(
            len(x)
            for x in road_junctions.values()
        )
    )

    # =========================================================
    # 2. BUILD OSM WAY -> r_id
    # =========================================================

    osm_way_to_rid = {}

    for osm_way_id, info in road_ways.items():

        identity = info["identity"]

        r_id = identity_to_rid.get(
            identity
        )

        if r_id is not None:

            osm_way_to_rid[
                osm_way_id
            ] = int(r_id)

    # =========================================================
    # 3. READ PBF
    #
    # We use the PBF ONLY to determine the order/topology of
    # junctions belonging to each road.
    #
    # We do NOT discover junctions here.
    # =========================================================

    road_graph = defaultdict(
        lambda: defaultdict(list)
    )

    class RoadTopologyHandler(
        osmium.SimpleHandler
    ):

        def way(self, w):

            r_id = osm_way_to_rid.get(
                w.id
            )

            if r_id is None:
                return

            nodes = []

            for node in w.nodes:

                if not node.location.valid():
                    continue

                node_id = int(
                    node.ref
                )

                nodes.append(
                    node_id
                )

                node_locations[
                    node_id
                ] = (
                    float(
                        node.location.lat
                    ),
                    float(
                        node.location.lon
                    )
                )

            if len(nodes) < 2:
                return

            # -------------------------------------------------
            # Add the ordered road topology.
            #
            # The graph is restricted to THIS r_id.
            # -------------------------------------------------

            for i in range(
                len(nodes) - 1
            ):

                a = nodes[i]
                b = nodes[i + 1]

                lat1, lon1 = node_locations[a]
                lat2, lon2 = node_locations[b]

                distance = haversine_m(
                    lat1,
                    lon1,
                    lat2,
                    lon2
                )

                road_graph[r_id][a].append(
                    (
                        b,
                        distance
                    )
                )

                road_graph[r_id][b].append(
                    (
                        a,
                        distance
                    )
                )

    print(
        "Reading PBF for road ordering..."
    )

    handler = RoadTopologyHandler()

    handler.apply_file(
        PBF_FILE,
        locations=True
    )

    print(
        "Finished reading PBF."
    )

    # =========================================================
    # 4. FOR EACH ROAD:
    #
    #    roads.csv
    #        ↓
    #    junctions.csv
    #        ↓
    #    all junctions containing this r_id
    #        ↓
    #    follow ONLY this road's topology
    #        ↓
    #    connect consecutive junctions
    # =========================================================

    connections = []

    seen = set()

    for r_id in road_df["r_id"]:

        r_id = int(r_id)

        junction_ids = road_junctions.get(
            r_id,
            set()
        )

        if len(junction_ids) < 2:
            continue

        # -----------------------------------------------------
        # Map OSM node -> logical junction.
        #
        # A merged junction can contain multiple OSM nodes.
        # -----------------------------------------------------

        road_junction_nodes = defaultdict(
            set
        )

        for j_id in junction_ids:

            row = junction_df[
                junction_df["j_id"] == j_id
            ]

            if row.empty:
                continue

            node_text = str(
                row.iloc[0]["osm_node_ids"]
            )

            for value in node_text.split("|"):

                value = value.strip()

                if not value:
                    continue

                try:
                    node_id = int(value)
                except ValueError:
                    continue

                road_junction_nodes[
                    j_id
                ].add(node_id)

        # -----------------------------------------------------
        # Reverse lookup:
        #
        # OSM node -> junction ID
        #
        # Only junctions belonging to THIS road are included.
        # -----------------------------------------------------

        node_to_j = {}

        for j_id, nodes in road_junction_nodes.items():

            for node_id in nodes:

                node_to_j[node_id] = j_id

        if len(node_to_j) < 2:
            continue

        graph = road_graph.get(
            r_id,
            {}
        )

        if not graph:
            continue

        # -----------------------------------------------------
        # Find the next junction from every junction node.
        #
        # Traversal is restricted to this r_id.
        # Therefore another road can NEVER be used to create
        # a connection.
        # -----------------------------------------------------

        road_connections = {}

        for start_j_id, start_nodes in (
            road_junction_nodes.items()
        ):

            for start_node in start_nodes:

                if start_node not in graph:
                    continue

                queue = deque()

                queue.append(
                    (
                        start_node,
                        None,
                        0.0
                    )
                )

                visited = set()

                while queue:

                    current, previous, distance = (
                        queue.popleft()
                    )

                    state = (
                        current,
                        previous
                    )

                    if state in visited:
                        continue

                    visited.add(state)

                    # -------------------------------------------------
                    # If we reach another junction, we found the
                    # next junction on this road.
                    # -------------------------------------------------

                    target_j_id = node_to_j.get(
                        current
                    )

                    if (
                        target_j_id is not None
                        and target_j_id != start_j_id
                    ):

                        j1 = min(
                            start_j_id,
                            target_j_id
                        )

                        j2 = max(
                            start_j_id,
                            target_j_id
                        )

                        key = (
                            r_id,
                            j1,
                            j2
                        )

                        old_distance = (
                            road_connections.get(
                                key
                            )
                        )

                        if (
                            old_distance is None
                            or distance
                            < old_distance
                        ):

                            road_connections[
                                key
                            ] = distance

                        # Do not continue through another
                        # junction. We only want consecutive
                        # junctions.
                        continue

                    # -------------------------------------------------
                    # Continue along THIS road only.
                    # -------------------------------------------------

                    for neighbour, edge_length in (
                        graph.get(
                            current,
                            []
                        )
                    ):

                        if neighbour == previous:
                            continue

                        queue.append(
                            (
                                neighbour,
                                current,
                                distance
                                + edge_length
                            )
                        )

        # -----------------------------------------------------
        # Add this road's connections.
        # -----------------------------------------------------

        for (
            key,
            distance
        ) in road_connections.items():

            if key in seen:
                continue

            seen.add(key)

            r_id_value, j1, j2 = key

            connections.append({
                "r_id":
                    r_id_value,

                "j_id1":
                    j1,

                "j_id2":
                    j2,

                "length_m":
                    round(
                        distance,
                        2
                    )
            })

    # =========================================================
    # 5. SAVE CONNECTIONS
    # =========================================================

    rows = []

    for c_id, connection in enumerate(
        connections,
        start=1
    ):

        rows.append({
            "c_id":
                c_id,

            "r_id":
                connection["r_id"],

            "j_id1":
                connection["j_id1"],

            "j_id2":
                connection["j_id2"],

            "length_m":
                connection["length_m"],
        })

    connection_df = pd.DataFrame(
        rows,
        columns=[
            "c_id",
            "r_id",
            "j_id1",
            "j_id2",
            "length_m",
        ],
    )

    connection_df.to_csv(
        CONNECTION_OUTPUT,
        index=False
    )

    print("--------------------------------------------")
    print(
        "Roads processed     :",
        len(road_df)
    )

    print(
        "Roads with junctions:",
        len(road_junctions)
    )

    print(
        "Connections         :",
        len(connection_df)
    )

    print(
        "Saved               :",
        CONNECTION_OUTPUT
    )

    print("--------------------------------------------")

    return connection_df


# ============================================================
# STEP 4 — GENERATE SYNTHETIC TRAFFIC
# ============================================================

BASE_SPEED = {
    "motorway": 95,
    "motorway_link": 65,
    "trunk": 80,
    "trunk_link": 60,
    "primary": 60,
    "primary_link": 50,
    "secondary": 45,
    "secondary_link": 35,
}


def traffic_multiplier(hour, weekday):

    if weekday < 5:

        if 7 <= hour <= 10:
            return random.uniform(0.30, 0.55)

        if 12 <= hour <= 14:
            return random.uniform(0.60, 0.80)

        if 17 <= hour <= 20:
            return random.uniform(0.25, 0.50)

        if 0 <= hour <= 5:
            return random.uniform(0.95, 1.05)

        return random.uniform(0.70, 0.90)

    else:

        if 10 <= hour <= 21:
            return random.uniform(0.65, 0.90)

        if 0 <= hour <= 5:
            return random.uniform(0.95, 1.05)

        return random.uniform(0.80, 1.00)


def traffic_level(speed, base_speed):

    ratio = speed / base_speed

    if ratio >= 0.95:
        return random.randint(0, 1)

    if ratio >= 0.80:
        return random.randint(2, 3)

    if ratio >= 0.65:
        return random.randint(4, 5)

    if ratio >= 0.50:
        return random.randint(6, 7)

    if ratio >= 0.35:
        return random.randint(8, 9)

    return 10


def generate_traffic(
    connection_df,
    road_df,
):
    print("\n" + "=" * 60)
    print("STEP 4/5 — GENERATING TRAFFIC")
    print("=" * 60)

    road_types = dict(
        zip(
            road_df["r_id"],
            road_df["r_type"]
        )
    )

    with open(
        TRAFFIC_OUTPUT,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "t_id",
            "c_id",
            "duration_sec",
            "traffic",
            "timestamp",
        ])

        t_id = 1

        for index, row in connection_df.iterrows():

            c_id = int(row["c_id"])
            r_id = int(row["r_id"])
            length_m = float(row["length_m"])

            road_type = road_types.get(
                r_id,
                "secondary"
            )

            base_speed = BASE_SPEED.get(
                road_type,
                40
            )

            for day_offset in range(
                NUM_WEEKS * 7
            ):

                day = (
                    START_DATE
                    + timedelta(
                        days=day_offset
                    )
                )

                weekday = day.weekday()

                for hour in range(24):

                    for _ in range(
                        SAMPLES_PER_HOUR
                    ):

                        multiplier = traffic_multiplier(
                            hour,
                            weekday
                        )

                        speed = (
                            base_speed
                            * multiplier
                            * random.uniform(
                                0.95,
                                1.05
                            )
                        )

                        speed = max(
                            speed,
                            5
                        )

                        duration = (
                            length_m
                            / (speed / 3.6)
                        )

                        traffic = traffic_level(
                            speed,
                            base_speed
                        )

                        minute = random.randint(
                            0,
                            59
                        )

                        second = random.randint(
                            0,
                            59
                        )

                        timestamp = day.replace(
                            hour=hour,
                            minute=minute,
                            second=second,
                        )

                        writer.writerow([
                            t_id,
                            c_id,
                            round(
                                duration,
                                2
                            ),
                            traffic,
                            timestamp.strftime(
                                "%Y-%m-%d %H:%M:%S"
                            ),
                        ])

                        t_id += 1

            if (
                index + 1
            ) % 100 == 0:

                print(
                    f"Traffic: "
                    f"{index + 1:,}/"
                    f"{len(connection_df):,} "
                    f"connections"
                )

    print("--------------------------------------------")
    print(
        "Traffic rows :",
        t_id - 1
    )
    print("Saved :", TRAFFIC_OUTPUT)
    print("--------------------------------------------")


# ============================================================
# STEP 5 — PREPARE ML DATASET
# ============================================================

def prepare_ml_dataset():

    print("\n" + "=" * 60)
    print("STEP 5/5 — PREPARING ML DATASET")
    print("=" * 60)

    roads = pd.read_csv(
        ROAD_OUTPUT
    )

    junctions = pd.read_csv(
        JUNCTION_OUTPUT
    )

    connections = pd.read_csv(
        CONNECTION_OUTPUT
    )

    traffic = pd.read_csv(
        TRAFFIC_OUTPUT
    )

    df = traffic.merge(
        connections,
        on="c_id",
        how="left"
    )

    df = df.merge(
        roads,
        on="r_id",
        how="left"
    )

    start = junctions.rename(
        columns={
            "j_id": "j_id1",
            "osm_node_id": "start_osm_node",
            "j_name": "start_name",
            "j_lat": "start_lat",
            "j_lon": "start_lon",
        }
    )

    end = junctions.rename(
        columns={
            "j_id": "j_id2",
            "osm_node_id": "end_osm_node",
            "j_name": "end_name",
            "j_lat": "end_lat",
            "j_lon": "end_lon",
        }
    )

    df = df.merge(
        start,
        on="j_id1",
        how="left"
    )

    df = df.merge(
        end,
        on="j_id2",
        how="left"
    )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"]
    )

    df["hour"] = (
        df["timestamp"].dt.hour
    )

    df["day"] = (
        df["timestamp"].dt.dayofweek
    )

    df.to_csv(
        MERGED_OUTPUT,
        index=False
    )

    ml = df[
        [
            "c_id",
            "length_m",
            "r_type",
            "hour",
            "day",
            "traffic",
            "duration_sec",
        ]
    ].copy()

    ml = pd.get_dummies(
        ml,
        columns=["r_type"],
        prefix="road",
        dtype=int,
    )

    ml.to_csv(
        ML_OUTPUT,
        index=False
    )

    print("--------------------------------------------")
    print(
        "Merged dataset shape :",
        df.shape
    )
    print(
        "ML dataset shape     :",
        ml.shape
    )
    print("Saved :", MERGED_OUTPUT)
    print("Saved :", ML_OUTPUT)
    print("--------------------------------------------")


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 60)
    print("       TAXI ROUTE ML DATASET PIPELINE")
    print("=" * 60)

    print("PBF:", PBF_FILE)

    print(
        "Center:",
        CENTER_LAT,
        CENTER_LON
    )

    print(
        "Radius:",
        RADIUS_KM,
        "km"
    )

    print(
        "Major highway types:",
        ", ".join(
            sorted(MAJOR_HIGHWAYS)
        )
    )

    print(
        "Junction merge distance:",
        MERGE_DISTANCE_METERS,
        "m"
    )

    print("=" * 60)

    # =====================================================
    # STEP 1 — ROADS
    # =====================================================

    (
        road_df,
        road_ways,
        identity_to_rid
    ) = extract_roads()

    # =====================================================
    # STEP 2 — ROAD NODES + JUNCTIONS
    #
    # build_network() returns EXACTLY 3 values.
    # =====================================================

    (
        road_node_df,
        node_locations,
        node_to_junction
    ) = build_network(
        road_df,
        road_ways,
        identity_to_rid
    )

    # =====================================================
    # STEP 3 — CONNECTIONS
    # =====================================================

    connection_df = create_connections(
        road_df,
        road_ways,
        identity_to_rid,
        road_node_df,
        node_locations,
        node_to_junction
    )

    # =====================================================
    # LOAD JUNCTIONS
    # =====================================================

    junction_df = pd.read_csv(
        JUNCTION_OUTPUT
    )

    # =====================================================
    # STEP 4 — TRAFFIC
    # =====================================================

    generate_traffic(
        connection_df,
        road_df
    )

    # =====================================================
    # STEP 5 — ML DATASET
    # =====================================================

    prepare_ml_dataset()

    # =====================================================
    # FINAL SUMMARY
    # =====================================================

    print("\n")
    print("=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)

    print(
        "roads.csv       :",
        len(road_df),
        "logical roads"
    )

    print(
        "junctions.csv   :",
        len(junction_df),
        "junctions"
    )

    print(
        "connections.csv :",
        len(connection_df),
        "connections"
    )

    print("=" * 60)


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()