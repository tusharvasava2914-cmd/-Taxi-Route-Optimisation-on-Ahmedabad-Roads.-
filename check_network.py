import pandas as pd
from collections import defaultdict, deque

JUNCTIONS_FILE = "junctions.csv"
CONNECTIONS_FILE = "connections.csv"


junctions = pd.read_csv(JUNCTIONS_FILE)
connections = pd.read_csv(CONNECTIONS_FILE)

# ---------------------------------------------------------
# Build undirected graph
# ---------------------------------------------------------

graph = defaultdict(set)

for _, row in connections.iterrows():

    a = int(row["j_id1"])
    b = int(row["j_id2"])

    graph[a].add(b)
    graph[b].add(a)


all_junctions = set(
    junctions["j_id"].astype(int)
)

# Include isolated junctions
for j in all_junctions:
    graph[j]


# ---------------------------------------------------------
# Find connected components
# ---------------------------------------------------------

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


components.sort(
    key=len,
    reverse=True
)


# ---------------------------------------------------------
# Results
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("NETWORK CONNECTIVITY CHECK")
print("=" * 60)

print(
    "Junctions       :",
    len(all_junctions)
)

print(
    "Connections     :",
    len(connections)
)

print(
    "Network pieces  :",
    len(components)
)

print("\nComponent sizes:")

for i, component in enumerate(
    components[:20],
    start=1
):

    print(
        f"Component {i:3d}: "
        f"{len(component):5d} junctions"
    )


# ---------------------------------------------------------
# Isolated / tiny components
# ---------------------------------------------------------

print("\n" + "-" * 60)
print("SMALL COMPONENTS")
print("-" * 60)

small = [
    component
    for component in components
    if len(component) <= 10
]

print(
    "Components <= 10 junctions:",
    len(small)
)

for i, component in enumerate(
    small[:20],
    start=1
):

    print(
        f"\nComponent size: {len(component)}"
    )

    rows = junctions[
        junctions["j_id"].isin(component)
    ]

    print(
        rows[
            [
                "j_id",
                "j_name",
                "j_lat",
                "j_lon"
            ]
        ].to_string(index=False)
    )


# ---------------------------------------------------------
# Final verdict
# ---------------------------------------------------------

print("\n" + "=" * 60)

if len(components) == 1:

    print(
        "RESULT: NETWORK IS FULLY CONNECTED"
    )

elif len(components) > 1:

    print(
        "RESULT: NETWORK IS IN MULTIPLE PIECES"
    )

    print(
        "Largest component:",
        len(components[0]),
        "junctions"
    )

    print(
        "Other components:",
        len(components) - 1
    )

print("=" * 60)