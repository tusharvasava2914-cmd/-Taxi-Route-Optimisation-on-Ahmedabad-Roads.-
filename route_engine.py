import pandas as pd
import networkx as nx
import joblib
import math


# ============================================================
# FILES
# ============================================================

MODEL_FILE = "best_model.pkl"
CONNECTION_FILE = "connections.csv"
ROAD_FILE = "roads.csv"
JUNCTION_FILE = "junctions.csv"
LANDMARK_FILE = "landmarks.csv"


# ============================================================
# LOAD DATA ONCE
# ============================================================

print("Loading route engine...")

model = joblib.load(MODEL_FILE)

connections = pd.read_csv(CONNECTION_FILE)
roads = pd.read_csv(ROAD_FILE)
junctions = pd.read_csv(JUNCTION_FILE)
landmarks = pd.read_csv(LANDMARK_FILE)

print("Model loaded.")
print("Connections:", len(connections))
print("Roads:", len(roads))
print("Junctions:", len(junctions))
print("Landmarks:", len(landmarks))


# ============================================================
# PREPARE CONNECTION DATA
# ============================================================

df = connections.merge(
    roads[
        ["r_id", "r_type", "r_name"]
    ],
    on="r_id",
    how="left"
)


# ============================================================
# BUILD JUNCTION LOOKUP
# ============================================================

junction_lookup = {}

for _, row in junctions.iterrows():

    junction_lookup[int(row["j_id"])] = {
        "name": row["j_name"],
        "lat": float(row["j_lat"]),
        "lon": float(row["j_lon"])
    }


# ============================================================
# HAVERSINE
# ============================================================

def haversine(
    lat1,
    lon1,
    lat2,
    lon2
):

    R = 6371000

    lat1 = math.radians(lat1)
    lon1 = math.radians(lon1)

    lat2 = math.radians(lat2)
    lon2 = math.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        math.sin(dlat / 2) ** 2
        +
        math.cos(lat1)
        * math.cos(lat2)
        * math.sin(dlon / 2) ** 2
    )

    c = 2 * math.atan2(
        math.sqrt(a),
        math.sqrt(1 - a)
    )

    return R * c


# ============================================================
# FIND NEAREST JUNCTION
# ============================================================

def nearest_junction(
    latitude,
    longitude
):

    best_id = None
    best_distance = float("inf")

    for j_id, data in junction_lookup.items():

        distance = haversine(
            latitude,
            longitude,
            data["lat"],
            data["lon"]
        )

        if distance < best_distance:

            best_distance = distance
            best_id = j_id

    return best_id, best_distance


# ============================================================
# FIND LANDMARK
# ============================================================

def get_landmark(
    landmark_id
):

    result = landmarks[
        landmarks["landmark_id"].astype(str)
        == str(landmark_id)
    ]

    if result.empty:

        raise ValueError(
            f"Landmark {landmark_id} not found."
        )

    row = result.iloc[0]

    return row


# ============================================================
# FIND ROUTE
# ============================================================

def find_route(
    start_landmark_id,
    destination_landmark_id,
    hour,
    day,
    traffic
):

    # --------------------------------------------------------
    # GET LANDMARKS
    # --------------------------------------------------------

    start_landmark = get_landmark(
        start_landmark_id
    )

    destination_landmark = get_landmark(
        destination_landmark_id
    )


    # --------------------------------------------------------
    # FIND NEAREST JUNCTIONS
    # --------------------------------------------------------

    start_junction, start_distance = nearest_junction(
        float(start_landmark["latitude"]),
        float(start_landmark["longitude"])
    )

    destination_junction, destination_distance = nearest_junction(
        float(destination_landmark["latitude"]),
        float(destination_landmark["longitude"])
    )


    # --------------------------------------------------------
    # PREPARE ML FEATURES
    # --------------------------------------------------------

    feature_names = model.feature_names_in_

    X = pd.DataFrame({

        "c_id": df["c_id"],

        "length_m": df["length_m"],

        "hour": hour,

        "day": day,

        "traffic": traffic

    })


    # --------------------------------------------------------
    # ONE-HOT ROAD TYPE
    # --------------------------------------------------------

    road_dummies = pd.get_dummies(
        df["r_type"],
        prefix="road",
        dtype=int
    )

    X = pd.concat(
        [
            X,
            road_dummies
        ],
        axis=1
    )


    # --------------------------------------------------------
    # MATCH TRAINING FEATURES
    # --------------------------------------------------------

    for feature in feature_names:

        if feature not in X.columns:

            X[feature] = 0


    X = X[
        feature_names
    ]


    # --------------------------------------------------------
    # ML PREDICTION
    # --------------------------------------------------------

    predicted_duration = model.predict(X)

    predicted_duration = pd.Series(
        predicted_duration
    ).clip(
        lower=1
    )

    df["predicted_duration_sec"] = (
        predicted_duration
    )


    # --------------------------------------------------------
    # BUILD GRAPH
    # --------------------------------------------------------

    G = nx.Graph()

    for _, row in df.iterrows():

        G.add_edge(

            int(row["j_id1"]),

            int(row["j_id2"]),

            weight=float(
                row["predicted_duration_sec"]
            ),

            length=float(
                row["length_m"]
            ),

            c_id=int(
                row["c_id"]
            ),

            r_id=int(
                row["r_id"]
            ),

            r_name=str(
                row["r_name"]
            ),

            r_type=str(
                row["r_type"]
            )
        )


    # --------------------------------------------------------
    # VALIDATE
    # --------------------------------------------------------

    if start_junction not in G:

        raise ValueError(
            "Starting landmark is not connected "
            "to the road network."
        )

    if destination_junction not in G:

        raise ValueError(
            "Destination landmark is not connected "
            "to the road network."
        )


    # --------------------------------------------------------
    # SHORTEST PATH
    # --------------------------------------------------------

    try:

        route = nx.shortest_path(

            G,

            source=start_junction,

            target=destination_junction,

            weight="weight"

        )

    except nx.NetworkXNoPath:

        raise ValueError(
            "No route exists between the selected landmarks."
        )


    # --------------------------------------------------------
    # ROUTE DETAILS
    # --------------------------------------------------------

    route_details = []

    total_distance = 0
    total_time = 0


    for i in range(
        len(route) - 1
    ):

        u = route[i]
        v = route[i + 1]

        edge = G[u][v]

        distance = float(
            edge["length"]
        )

        duration = float(
            edge["weight"]
        )

        total_distance += distance
        total_time += duration


        route_details.append({

            "from": u,

            "to": v,

            "road": edge["r_name"],

            "road_type": edge["r_type"],

            "distance_m": distance,

            "predicted_time_sec": duration

        })


    # --------------------------------------------------------
    # MAP COORDINATES
    # --------------------------------------------------------

    route_coordinates = []

    for j_id in route:

        data = junction_lookup[
            int(j_id)
        ]

        route_coordinates.append({

            "lat": data["lat"],

            "lon": data["lon"],

            "j_id": int(j_id)

        })


    # --------------------------------------------------------
    # SAVE RESULT
    # --------------------------------------------------------

    output = pd.DataFrame(
        route_details
    )

    output.to_csv(
        "optimal_route.csv",
        index=False
    )


    # --------------------------------------------------------
    # RETURN RESULT
    # --------------------------------------------------------

    return {

        "start": {

            "name": str(
                start_landmark["name"]
            ),

            "latitude": float(
                start_landmark["latitude"]
            ),

            "longitude": float(
                start_landmark["longitude"]
            ),

            "junction": int(
                start_junction
            )

        },

        "destination": {

            "name": str(
                destination_landmark["name"]
            ),

            "latitude": float(
                destination_landmark["latitude"]
            ),

            "longitude": float(
                destination_landmark["longitude"]
            ),

            "junction": int(
                destination_junction
            )

        },

        "start_junction_distance_m":
            round(start_distance, 1),

        "destination_junction_distance_m":
            round(destination_distance, 1),

        "distance_km":
            round(
                total_distance / 1000,
                2
            ),

        "time_minutes":
            round(
                total_time / 60,
                2
            ),

        "junction_count":
            len(route),

        "route_coordinates":
            route_coordinates,

        "route_details":
            route_details

    }