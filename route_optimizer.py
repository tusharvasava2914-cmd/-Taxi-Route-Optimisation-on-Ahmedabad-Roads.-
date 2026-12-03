import pandas as pd
import numpy as np
import networkx as nx
import joblib

from datetime import datetime
from zoneinfo import ZoneInfo


# ============================================================
# CONFIGURATION
# ============================================================

DURATION_MODEL_FILE = "best_model.pkl"
TRAFFIC_MODEL_FILE = "traffic_model.pkl"

CONNECTION_FILE = "connections.csv"
ROAD_FILE = "roads.csv"
JUNCTION_FILE = "junctions.csv"
LANDMARK_FILE = "landmarks_with_junctions.csv"

OUTPUT_FILE = "optimal_route.csv"

TIMEZONE = "Asia/Kolkata"


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("\n" + "=" * 70)
    print("                 LOADING ROUTE DATA")
    print("=" * 70)

    duration_model = joblib.load(
        DURATION_MODEL_FILE
    )

    traffic_package = joblib.load(
        TRAFFIC_MODEL_FILE
    )

    # traffic_model.pkl was saved as:
    #
    # {
    #     "model": best_traffic_model,
    #     "features": [...]
    # }

    traffic_model = traffic_package["model"]

    traffic_features = traffic_package["features"]

    connections = pd.read_csv(
        CONNECTION_FILE
    )

    roads = pd.read_csv(
        ROAD_FILE
    )

    junctions = pd.read_csv(
        JUNCTION_FILE
    )

    landmarks = pd.read_csv(
        LANDMARK_FILE
    )

    print(
        "Duration model :",
        DURATION_MODEL_FILE
    )

    print(
        "Traffic model  :",
        TRAFFIC_MODEL_FILE
    )

    print(
        f"Connections : {len(connections):,}"
    )

    print(
        f"Roads       : {len(roads):,}"
    )

    print(
        f"Junctions   : {len(junctions):,}"
    )

    print(
        f"Landmarks   : {len(landmarks):,}"
    )

    return (
        duration_model,
        traffic_model,
        traffic_features,
        connections,
        roads,
        junctions,
        landmarks
    )


# ============================================================
# VALIDATE DATA
# ============================================================

def validate_data(
    duration_model,
    traffic_model,
    connections,
    roads,
    junctions,
    landmarks
):

    print("\nValidating data...")

    required_connections = [
        "c_id",
        "r_id",
        "j_id1",
        "j_id2",
        "length_m"
    ]

    required_roads = [
        "r_id",
        "r_name",
        "r_type"
    ]

    required_junctions = [
        "j_id",
        "j_lat",
        "j_lon"
    ]

    required_landmarks = [
        "landmark_id",
        "name",
        "latitude",
        "longitude",
        "type",
        "j_id",
        "junction_distance_m"
    ]

    for column in required_connections:

        if column not in connections.columns:

            raise ValueError(
                f"connections.csv is missing: {column}"
            )

    for column in required_roads:

        if column not in roads.columns:

            raise ValueError(
                f"roads.csv is missing: {column}"
            )

    for column in required_junctions:

        if column not in junctions.columns:

            raise ValueError(
                f"junctions.csv is missing: {column}"
            )

    missing_landmarks = [
        column
        for column in required_landmarks
        if column not in landmarks.columns
    ]

    if missing_landmarks:

        raise ValueError(
            "landmarks_with_junctions.csv is missing:\n"
            + ", ".join(missing_landmarks)
        )

    if not hasattr(
        duration_model,
        "feature_names_in_"
    ):

        raise ValueError(
            "best_model.pkl does not contain "
            "feature_names_in_."
        )

    print("Validation successful.")


# ============================================================
# PREPARE CONNECTIONS
# ============================================================

def prepare_connections(
    connections,
    roads
):

    print("\nPreparing road network...")

    df = connections.merge(
        roads[
            [
                "r_id",
                "r_name",
                "r_type"
            ]
        ],
        on="r_id",
        how="left"
    )

    df = df.dropna(
        subset=[
            "j_id1",
            "j_id2",
            "length_m",
            "r_type"
        ]
    ).copy()

    numeric_columns = [
        "c_id",
        "r_id",
        "j_id1",
        "j_id2",
        "length_m"
    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(
        subset=numeric_columns
    )

    df["c_id"] = df["c_id"].astype(int)
    df["r_id"] = df["r_id"].astype(int)
    df["j_id1"] = df["j_id1"].astype(int)
    df["j_id2"] = df["j_id2"].astype(int)

    return df.reset_index(
        drop=True
    )


# ============================================================
# PREPARE LANDMARKS
# ============================================================

def prepare_landmarks(
    landmarks
):

    landmarks = landmarks.copy()

    landmarks["name"] = (
        landmarks["name"]
        .astype(str)
        .str.strip()
    )

    landmarks = landmarks[
        landmarks["name"] != ""
    ].copy()

    landmarks["j_id"] = pd.to_numeric(
        landmarks["j_id"],
        errors="coerce"
    )

    landmarks = landmarks.dropna(
        subset=["j_id"]
    )

    landmarks["j_id"] = (
        landmarks["j_id"]
        .astype(int)
    )

    landmarks["_search_name"] = (
        landmarks["name"]
        .str.lower()
    )

    return landmarks.reset_index(
        drop=True
    )


# ============================================================
# FIND LANDMARK
# ============================================================

def find_landmark(
    landmarks,
    identifier
):

    search = (
        str(identifier)
        .strip()
        .lower()
    )

    # --------------------------------------------------------
    # 1. EXACT LANDMARK ID MATCH
    #
    # The website sends values such as:
    # L0567
    #
    # Accept IDs directly so the UI does not have to convert
    # them into names first.
    # --------------------------------------------------------

    if "landmark_id" in landmarks.columns:

        exact_id = landmarks[
            landmarks["landmark_id"]
            .astype(str)
            .str.strip()
            .str.lower()
            == search
        ]

        if len(exact_id) == 1:

            return exact_id.iloc[0]

        if len(exact_id) > 1:

            raise ValueError(
                f"Multiple landmarks have ID "
                f"'{identifier}'."
            )

    # --------------------------------------------------------
    # 2. EXACT NAME MATCH
    # --------------------------------------------------------

    exact = landmarks[
        landmarks["_search_name"] == search
    ]

    if len(exact) == 1:

        return exact.iloc[0]

    if len(exact) > 1:

        raise ValueError(
            f"Multiple landmarks have the name "
            f"'{identifier}'."
        )

    # --------------------------------------------------------
    # 3. PARTIAL NAME MATCH
    # --------------------------------------------------------

    partial = landmarks[
        landmarks["_search_name"]
        .str.contains(
            search,
            regex=False,
            na=False
        )
    ]

    if len(partial) == 1:

        return partial.iloc[0]

    if len(partial) > 1:

        print(
            f"\nMultiple landmarks matched "
            f"'{identifier}':"
        )

        for _, row in partial.iterrows():

            print(
                f"  {row['name']} "
                f"({row['type']}) "
                f"[{row['landmark_id']}]"
            )

        raise ValueError(
            "Please select a specific landmark."
        )

    raise ValueError(
        f"Landmark not found: {identifier}"
    )


# ============================================================
# GET MAIN CONNECTED COMPONENT
# ============================================================

def get_main_component(
    connections
):

    print("\nChecking network connectivity...")

    graph = nx.Graph()

    graph.add_edges_from(
        connections[
            [
                "j_id1",
                "j_id2"
            ]
        ].itertuples(
            index=False,
            name=None
        )
    )

    if graph.number_of_nodes() == 0:

        raise ValueError(
            "The road network is empty."
        )

    components = list(
        nx.connected_components(
            graph
        )
    )

    largest = max(
        components,
        key=len
    )

    print(
        "Connected components:",
        len(components)
    )

    print(
        "Largest component:",
        len(largest),
        "junctions"
    )

    return largest


# ============================================================
# GET ROUTING JUNCTION
# ============================================================

def get_routing_junction(
    landmark,
    junctions,
    main_component
):

    mapped_junction = int(
        landmark["j_id"]
    )

    # Normal case
    if mapped_junction in main_component:

        return mapped_junction

    print(
        f"\nWarning: junction "
        f"{mapped_junction} is outside "
        "the main network."
    )

    print(
        "Finding nearest main-network junction..."
    )

    landmark_lat = float(
        landmark["latitude"]
    )

    landmark_lon = float(
        landmark["longitude"]
    )

    candidates = junctions[
        junctions["j_id"].isin(
            main_component
        )
    ].copy()

    lat_distance = (
        candidates["j_lat"]
        - landmark_lat
    ) * 111320

    lon_distance = (
        candidates["j_lon"]
        - landmark_lon
    ) * 111320 * np.cos(
        np.radians(
            landmark_lat
        )
    )

    distance = np.sqrt(
        lat_distance ** 2
        +
        lon_distance ** 2
    )

    nearest_index = distance.idxmin()

    nearest_junction = int(
        candidates.loc[
            nearest_index,
            "j_id"
        ]
    )

    print(
        "Replacement junction:",
        nearest_junction
    )

    return nearest_junction


# ============================================================
# NORMALIZE ROAD TYPE
# ============================================================

def normalize_road_type(
    road_type
):

    road_type = str(
        road_type
    ).strip().lower()

    if road_type == "motorway_link":
        return "motorway"

    if road_type == "trunk_link":
        return "trunk"

    if road_type == "primary_link":
        return "primary"

    if road_type == "secondary_link":
        return "secondary"

    return road_type


# ============================================================
# GET DATE / TIME
# ============================================================

def get_route_datetime():

    print("\n" + "=" * 70)
    print("                    ROUTE TIME")
    print("=" * 70)

    print(
        "Press ENTER to use the current date/time."
    )

    print(
        "Or enter a specific date/time:"
    )

    print(
        "YYYY-MM-DD HH:MM"
    )

    value = input(
        "\nDate/time: "
    ).strip()

    timezone = ZoneInfo(
        TIMEZONE
    )

    # --------------------------------------------------------
    # CURRENT DATE/TIME
    # --------------------------------------------------------

    if value == "":

        current_time = datetime.now(
            timezone
        )

        print(
            "\nUsing current time:"
        )

        print(
            current_time.strftime(
                "%Y-%m-%d %H:%M %A"
            )
        )

        return current_time

    # --------------------------------------------------------
    # SPECIFIC DATE/TIME
    # --------------------------------------------------------

    try:

        requested_time = datetime.strptime(
            value,
            "%Y-%m-%d %H:%M"
        )

    except ValueError:

        raise ValueError(
            "Invalid date/time format.\n"
            "Use: YYYY-MM-DD HH:MM"
        )

    requested_time = requested_time.replace(
        tzinfo=timezone
    )

    print(
        "\nUsing requested time:"
    )

    print(
        requested_time.strftime(
            "%Y-%m-%d %H:%M %A"
        )
    )

    return requested_time


# ============================================================
# PREDICT TRAFFIC
# ============================================================

def predict_traffic(
    connections,
    traffic_model,
    traffic_features,
    hour,
    day
):

    print("\n" + "=" * 70)
    print("                  TRAFFIC PREDICTION")
    print("=" * 70)

    print(
        f"Hour : {hour}"
    )

    print(
        f"Day  : {day}"
    )

    # --------------------------------------------------------
    # IMPORTANT
    #
    # The traffic model was trained using:
    #
    # length_m
    # hour
    # day
    # road type columns
    #
    # Therefore length_m MUST be included.
    # --------------------------------------------------------

    X = pd.DataFrame(
        index=connections.index
    )

    X["length_m"] = (
        connections[
            "length_m"
        ].astype(float)
    )

    X["hour"] = hour

    X["day"] = day

    # --------------------------------------------------------
    # ROAD TYPE
    # --------------------------------------------------------

    road_types = (
        connections["r_type"]
        .apply(
            normalize_road_type
        )
    )

    road_dummies = pd.get_dummies(
        road_types,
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
    # EXACT TRAINING FEATURES
    # --------------------------------------------------------

    for feature in traffic_features:

        if feature not in X.columns:

            X[feature] = 0

    # Remove anything not used during training

    X = X[
        traffic_features
    ]

    X = X.apply(
        pd.to_numeric,
        errors="coerce"
    ).fillna(0)

    # --------------------------------------------------------
    # PREDICT
    # --------------------------------------------------------

    predictions = traffic_model.predict(
        X
    )

    predictions = np.asarray(
        predictions,
        dtype=float
    )

    # Traffic range = 0 to 10

    predictions = np.clip(
        predictions,
        0,
        10
    )

    result = connections.copy()

    result[
        "predicted_traffic"
    ] = predictions

    print(
        "Traffic prediction completed."
    )

    print(
        f"Average predicted traffic: "
        f"{predictions.mean():.2f}/10"
    )

    print(
        f"Minimum predicted traffic: "
        f"{predictions.min():.2f}/10"
    )

    print(
        f"Maximum predicted traffic: "
        f"{predictions.max():.2f}/10"
    )

    return result


# ============================================================
# CREATE DURATION MODEL FEATURES
# ============================================================

def create_duration_features(
    connections,
    duration_model,
    hour,
    day
):

    print(
        "\nPreparing travel-time features..."
    )

    feature_names = list(
        duration_model.feature_names_in_
    )

    X = pd.DataFrame(
        index=connections.index
    )

    # --------------------------------------------------------
    # Numerical features
    # --------------------------------------------------------

    X["length_m"] = (
        connections[
            "length_m"
        ].astype(float)
    )

    X["hour"] = hour

    X["day"] = day

    X["traffic"] = (
        connections[
            "predicted_traffic"
        ].astype(float)
    )

    # --------------------------------------------------------
    # ROAD TYPE
    # --------------------------------------------------------

    road_types = (
        connections["r_type"]
        .apply(
            normalize_road_type
        )
    )

    road_dummies = pd.get_dummies(
        road_types,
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
    # MATCH EXACT TRAINING FEATURES
    # --------------------------------------------------------

    for feature in feature_names:

        if feature not in X.columns:

            X[feature] = 0

    X = X[
        feature_names
    ]

    X = X.apply(
        pd.to_numeric,
        errors="coerce"
    ).fillna(0)

    return X


# ============================================================
# PREDICT TRAVEL TIME
# ============================================================

def predict_duration(
    connections,
    duration_model,
    hour,
    day
):

    print("\n" + "=" * 70)
    print("                 TRAVEL-TIME PREDICTION")
    print("=" * 70)

    X = create_duration_features(
        connections,
        duration_model,
        hour,
        day
    )

    predictions = duration_model.predict(
        X
    )

    predictions = np.asarray(
        predictions,
        dtype=float
    )

    predictions = np.nan_to_num(
        predictions,
        nan=1.0,
        posinf=1.0,
        neginf=1.0
    )

    predictions = np.maximum(
        predictions,
        1.0
    )

    result = connections.copy()

    result[
        "predicted_duration_sec"
    ] = predictions

    print(
        "Travel-time prediction completed."
    )

    return result


# ============================================================
# BUILD ROUTING GRAPH
# ============================================================

def build_graph(
    connections
):

    print("\nBuilding weighted routing graph...")

    graph = nx.Graph()

    for row in connections.itertuples(
        index=False
    ):

        j1 = int(
            row.j_id1
        )

        j2 = int(
            row.j_id2
        )

        edge_data = {

            "weight":
                float(
                    row.predicted_duration_sec
                ),

            "length_m":
                float(
                    row.length_m
                ),

            "c_id":
                int(
                    row.c_id
                ),

            "r_id":
                int(
                    row.r_id
                ),

            "r_name":
                str(
                    row.r_name
                ),

            "r_type":
                str(
                    row.r_type
                ),

            "traffic":
                float(
                    row.predicted_traffic
                )
        }

        # ----------------------------------------------------
        # If two connections connect the same junctions,
        # keep the faster one.
        # ----------------------------------------------------

        if graph.has_edge(
            j1,
            j2
        ):

            existing = graph[
                j1
            ][
                j2
            ]

            if (
                edge_data["weight"]
                <
                existing["weight"]
            ):

                graph[
                    j1
                ][
                    j2
                ].update(
                    edge_data
                )

        else:

            graph.add_edge(
                j1,
                j2,
                **edge_data
            )

    print(
        "Graph nodes:",
        graph.number_of_nodes()
    )

    print(
        "Graph edges:",
        graph.number_of_edges()
    )

    return graph


# ============================================================
# FIND OPTIMAL ROUTE
# ============================================================

def find_route(
    start_name,
    destination_name,
    route_datetime
):

    # --------------------------------------------------------
    # TIME FEATURES
    # --------------------------------------------------------

    hour = route_datetime.hour

    day = route_datetime.weekday()

    # Monday = 0
    # Tuesday = 1
    # ...
    # Sunday = 6

    # --------------------------------------------------------
    # LOAD
    # --------------------------------------------------------

    (
        duration_model,
        traffic_model,
        traffic_features,
        connections,
        roads,
        junctions,
        landmarks
    ) = load_data()

    # --------------------------------------------------------
    # VALIDATE
    # --------------------------------------------------------

    validate_data(
        duration_model,
        traffic_model,
        connections,
        roads,
        junctions,
        landmarks
    )

    # --------------------------------------------------------
    # PREPARE
    # --------------------------------------------------------

    connections = prepare_connections(
        connections,
        roads
    )

    landmarks = prepare_landmarks(
        landmarks
    )

    # --------------------------------------------------------
    # FIND LANDMARKS
    # --------------------------------------------------------

    start_landmark = find_landmark(
        landmarks,
        start_name
    )

    destination_landmark = find_landmark(
        landmarks,
        destination_name
    )

    # --------------------------------------------------------
    # MAIN NETWORK
    # --------------------------------------------------------

    main_component = get_main_component(
        connections
    )

    # --------------------------------------------------------
    # LANDMARK → JUNCTION
    # --------------------------------------------------------

    start_junction = get_routing_junction(
        start_landmark,
        junctions,
        main_component
    )

    destination_junction = get_routing_junction(
        destination_landmark,
        junctions,
        main_component
    )

    # --------------------------------------------------------
    # DISPLAY REQUEST
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("                    ROUTE REQUEST")
    print("=" * 70)

    print(
        f"Start       : "
        f"{start_landmark['name']}"
    )

    print(
        f"Destination : "
        f"{destination_landmark['name']}"
    )

    print(
        f"Date        : "
        f"{route_datetime.strftime('%Y-%m-%d')}"
    )

    print(
        f"Time        : "
        f"{route_datetime.strftime('%H:%M')}"
    )

    print(
        f"Day         : "
        f"{route_datetime.strftime('%A')}"
    )

    print(
        f"Start junction       : "
        f"{start_junction}"
    )

    print(
        f"Destination junction : "
        f"{destination_junction}"
    )

    # --------------------------------------------------------
    # PREDICT TRAFFIC
    # --------------------------------------------------------

    connections = predict_traffic(
        connections,
        traffic_model,
        traffic_features,
        hour,
        day
    )

    # --------------------------------------------------------
    # PREDICT TRAVEL TIME
    # --------------------------------------------------------

    connections = predict_duration(
        connections,
        duration_model,
        hour,
        day
    )

    # --------------------------------------------------------
    # BUILD GRAPH
    # --------------------------------------------------------

    graph = build_graph(
        connections
    )

    # --------------------------------------------------------
    # CHECK JUNCTIONS
    # --------------------------------------------------------

    if start_junction not in graph:

        raise ValueError(
            f"Starting junction "
            f"{start_junction} "
            "is not in the graph."
        )

    if destination_junction not in graph:

        raise ValueError(
            f"Destination junction "
            f"{destination_junction} "
            "is not in the graph."
        )

    # --------------------------------------------------------
    # DIJKSTRA
    # --------------------------------------------------------

    print(
        "\nFinding fastest route..."
    )

    try:

        route = nx.shortest_path(
            graph,
            source=start_junction,
            target=destination_junction,
            weight="weight"
        )

    except nx.NetworkXNoPath:

        raise ValueError(
            "No route exists between "
            "the selected landmarks."
        )

    # --------------------------------------------------------
    # ROUTE DETAILS
    # --------------------------------------------------------

    total_distance = 0.0

    total_time = 0.0

    route_rows = []

    for i in range(
        len(route) - 1
    ):

        u = route[i]

        v = route[i + 1]

        edge = graph[
            u
        ][
            v
        ]

        distance = float(
            edge["length_m"]
        )

        duration = float(
            edge["weight"]
        )

        traffic = float(
            edge["traffic"]
        )

        total_distance += distance

        total_time += duration

        route_rows.append({

            "sequence":
                i + 1,

            "from_junction":
                u,

            "to_junction":
                v,

            "c_id":
                edge["c_id"],

            "r_id":
                edge["r_id"],

            "road":
                edge["r_name"],

            "road_type":
                edge["r_type"],

            "predicted_traffic":
                round(
                    traffic,
                    2
                ),

            "distance_m":
                round(
                    distance,
                    2
                ),

            "predicted_time_sec":
                round(
                    duration,
                    2
                )
        })

    route_df = pd.DataFrame(
        route_rows
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    route_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    return {

        "start":
            start_landmark["name"],

        "destination":
            destination_landmark["name"],

        "datetime":
            route_datetime,

        "start_junction":
            start_junction,

        "destination_junction":
            destination_junction,

        "junction_path":
            route,

        "connection_path":
            route_df["c_id"].astype(int).tolist(),

        "route":
            route_df,

        "distance_km":
            total_distance / 1000,

        "time_min":
            total_time / 60,

        "time_sec":
            total_time
    }


# ============================================================
# DISPLAY RESULT
# ============================================================

def display_result(
    result
):

    print("\n")
    print("=" * 75)
    print("                       OPTIMAL TAXI ROUTE")
    print("=" * 75)

    print(
        f"Start       : "
        f"{result['start']}"
    )

    print(
        f"Destination : "
        f"{result['destination']}"
    )

    print(
        f"Date/time   : "
        f"{result['datetime'].strftime('%Y-%m-%d %H:%M')}"
    )

    print(
        f"Day         : "
        f"{result['datetime'].strftime('%A')}"
    )

    print(
        f"\nStart Junction       : "
        f"{result['start_junction']}"
    )

    print(
        f"Destination Junction : "
        f"{result['destination_junction']}"
    )

    print(
        "\nJunction Path:"
    )

    print(
        " -> ".join(
            map(
                str,
                result["junction_path"]
            )
        )
    )

    print(
        "\nRoute Details:"
    )

    print(
        result[
            "route"
        ].to_string(
            index=False
        )
    )

    print("\n")
    print("=" * 75)
    print("                         ROUTE SUMMARY")
    print("=" * 75)

    print(
        f"Total Distance : "
        f"{result['distance_km']:.2f} km"
    )

    print(
        f"Predicted Time : "
        f"{result['time_min']:.2f} minutes"
    )

    print(
        f"Predicted Time : "
        f"{result['time_sec']:.2f} seconds"
    )

    print("=" * 75)

    print(
        f"\nRoute saved to: "
        f"{OUTPUT_FILE}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 75)
    print("                     TAXI ROUTE OPTIMIZER")
    print("=" * 75)

    start = input(
        "\nStarting landmark ID or name: "
    ).strip()

    destination = input(
        "Destination landmark ID or name: "
    ).strip()

    route_datetime = get_route_datetime()

    try:

        result = find_route(
            start_name=start,
            destination_name=destination,
            route_datetime=route_datetime
        )

        display_result(
            result
        )

    except Exception as error:

        print("\n" + "=" * 70)
        print("ERROR")
        print("=" * 70)

        print(
            error
        )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()