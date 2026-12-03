import pandas as pd
from collections import defaultdict, deque


# ============================================================
# FILES
# ============================================================

JUNCTIONS_FILE = "junctions.csv"
CONNECTIONS_FILE = "connections.csv"
ROADS_FILE = "roads.csv"
TRAFFIC_FILE = "traffic.csv"

# New output files
NEW_JUNCTIONS_FILE = "junctions_main.csv"
NEW_CONNECTIONS_FILE = "connections_main.csv"
NEW_ROADS_FILE = "roads_main.csv"
NEW_TRAFFIC_FILE = "traffic_main.csv"


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 60)
print("KEEPING LARGEST CONNECTED ROAD NETWORK")
print("=" * 60)

junctions = pd.read_csv(JUNCTIONS_FILE)
connections = pd.read_csv(CONNECTIONS_FILE)
roads = pd.read_csv(ROADS_FILE)
traffic = pd.read_csv(TRAFFIC_FILE)

print("\nOriginal data:")
print("Junctions   :", len(junctions))
print("Connections :", len(connections))
print("Roads       :", len(roads))
print("Traffic     :", len(traffic))


# ============================================================
# 1. BUILD JUNCTION GRAPH
# ============================================================

graph = defaultdict(set)

all_junctions = set(
    junctions["j_id"].astype(int)
)

# Make sure every junction exists in graph,
# including junctions with zero connections.
for j_id in all_junctions:
    graph[j_id]


for _, row in connections.iterrows():

    j1 = int(row["j_id1"])
    j2 = int(row["j_id2"])

    graph[j1].add(j2)
    graph[j2].add(j1)


# ============================================================
# 2. FIND CONNECTED COMPONENTS
# ============================================================

visited = set()
components = []

for start in all_junctions:

    if start in visited:
        continue

    component = set()

    queue = deque([start])
    visited.add(start)

    while queue:

        current = queue.popleft()

        component.add(current)

        for neighbour in graph[current]:

            if neighbour not in visited:

                visited.add(neighbour)
                queue.append(neighbour)

    components.append(component)


# Largest component first
components.sort(
    key=len,
    reverse=True
)


print("\nConnected components:")
print("Number of components :", len(components))

for i, component in enumerate(
    components[:10],
    start=1
):
    print(
        f"Component {i}: "
        f"{len(component)} junctions"
    )


# ============================================================
# 3. KEEP ONLY THE MAIN NETWORK
# ============================================================

main_junctions = components[0]

removed_junctions = (
    all_junctions
    - main_junctions
)

print("\nMain network:")
print(
    "Junctions kept   :",
    len(main_junctions)
)

print(
    "Junctions removed:",
    len(removed_junctions)
)


# ============================================================
# 4. FILTER JUNCTIONS
# ============================================================

junctions_main = junctions[
    junctions["j_id"].astype(int).isin(
        main_junctions
    )
].copy()


# ============================================================
# 5. FILTER CONNECTIONS
#
# Both ends must belong to the main network.
# ============================================================

connections_main = connections[
    connections["j_id1"].astype(int).isin(
        main_junctions
    )
    &
    connections["j_id2"].astype(int).isin(
        main_junctions
    )
].copy()


# ============================================================
# 6. FILTER ROADS
#
# Keep only roads that are actually used by at least
# one remaining connection.
# ============================================================

used_road_ids = set(
    connections_main["r_id"]
    .astype(int)
)

roads_main = roads[
    roads["r_id"].astype(int).isin(
        used_road_ids
    )
].copy()


# ============================================================
# 7. FILTER TRAFFIC
#
# Traffic normally references c_id.
#
# Keep only traffic belonging to remaining connections.
# ============================================================

if "c_id" in traffic.columns:

    remaining_connection_ids = set(
        connections_main["c_id"]
        .astype(int)
    )

    traffic_main = traffic[
        traffic["c_id"].astype(int).isin(
            remaining_connection_ids
        )
    ].copy()

else:

    print(
        "\nWARNING: traffic.csv does not contain c_id."
    )

    traffic_main = traffic.copy()


# ============================================================
# 8. SAVE NEW FILES
# ============================================================

junctions_main.to_csv(
    NEW_JUNCTIONS_FILE,
    index=False
)

connections_main.to_csv(
    NEW_CONNECTIONS_FILE,
    index=False
)

roads_main.to_csv(
    NEW_ROADS_FILE,
    index=False
)

traffic_main.to_csv(
    NEW_TRAFFIC_FILE,
    index=False
)


# ============================================================
# 9. SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("MAIN NETWORK CREATED")
print("=" * 60)

print(
    "Junctions   :",
    len(junctions_main),
    " / ",
    len(junctions)
)

print(
    "Connections :",
    len(connections_main),
    " / ",
    len(connections)
)

print(
    "Roads       :",
    len(roads_main),
    " / ",
    len(roads)
)

print(
    "Traffic     :",
    len(traffic_main),
    " / ",
    len(traffic)
)

print("\nSaved:")

print(
    NEW_JUNCTIONS_FILE
)

print(
    NEW_CONNECTIONS_FILE
)

print(
    NEW_ROADS_FILE
)

print(
    NEW_TRAFFIC_FILE
)

print("=" * 60)