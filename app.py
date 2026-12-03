from flask import (
    Flask,
    render_template,
    jsonify,
    request
)

import pandas as pd
import json
from datetime import datetime
from zoneinfo import ZoneInfo

from route_optimizer import find_route


# ============================================================
# APP
# ============================================================

app = Flask(__name__)


# ============================================================
# CONFIGURATION
# ============================================================

LANDMARK_FILE = "landmarks_with_junctions.csv"

TIMEZONE = "Asia/Kolkata"


# ============================================================
# LOAD LANDMARKS
# ============================================================

landmarks = pd.read_csv(
    LANDMARK_FILE
)


# ============================================================
# PREPARE LANDMARK DATA FOR UI
# ============================================================

def get_landmark_records():

    records = []

    required_columns = [
        "landmark_id",
        "name",
        "latitude",
        "longitude",
        "type"
    ]

    for column in required_columns:

        if column not in landmarks.columns:

            raise ValueError(
                f"{LANDMARK_FILE} is missing "
                f"column: {column}"
            )

    for _, row in landmarks.iterrows():

        records.append({

            "landmark_id":
                str(row["landmark_id"]),

            "name":
                str(row["name"]),

            "latitude":
                float(row["latitude"]),

            "longitude":
                float(row["longitude"]),

            "type":
                str(row["type"])
        })

    return records


# ============================================================
# HOME PAGE
# ============================================================

@app.route("/")
def home():

    landmark_records = (
        get_landmark_records()
    )

    return render_template(
        "index.html",
        landmarks=landmark_records
    )


# ============================================================
# PARSE DATE / TIME
# ============================================================

def get_route_datetime(data):

    timezone = ZoneInfo(
        TIMEZONE
    )

    # --------------------------------------------------------
    # If frontend did not send date/time:
    # use current India time.
    # --------------------------------------------------------

    date_value = data.get(
        "date"
    )

    time_value = data.get(
        "time"
    )

    if not date_value or not time_value:

        return datetime.now(
            timezone
        )

    # --------------------------------------------------------
    # Specific date/time
    # --------------------------------------------------------

    try:

        route_datetime = datetime.strptime(
            f"{date_value} {time_value}",
            "%Y-%m-%d %H:%M"
        )

    except ValueError:

        raise ValueError(
            "Invalid date/time. "
            "Expected YYYY-MM-DD HH:MM."
        )

    return route_datetime.replace(
        tzinfo=timezone
    )


# ============================================================
# CALCULATE AVERAGE ROUTE TRAFFIC
# ============================================================

def get_route_traffic(result):

    route_df = result.get(
        "route"
    )

    if route_df is None:

        return None

    if len(route_df) == 0:

        return None

    if "predicted_traffic" not in route_df.columns:

        return None

    values = pd.to_numeric(
        route_df["predicted_traffic"],
        errors="coerce"
    ).dropna()

    if values.empty:

        return None

    return round(
        float(values.mean()),
        2
    )


# ============================================================
# MAKE RESULT JSON-SAFE
# ============================================================

def serialize_result(result):

    route_df = result.get(
        "route"
    )

    if isinstance(
        route_df,
        pd.DataFrame
    ):

        route_details = (
            route_df
            .replace(
                {float("nan"): None}
            )
            .to_dict(
                orient="records"
            )
        )

    else:

        route_details = []


    # --------------------------------------------------------
    # Route coordinates
    #
    # IMPORTANT:
    # Do not draw the route by connecting junction centers.
    #
    # connection_geometry.csv contains the ordered OSM nodes
    # for every junction-to-junction connection. We stitch
    # those geometries together in the same order returned by
    # the optimizer.
    # --------------------------------------------------------

    junction_path = result.get(
        "junction_path",
        []
    )

    junctions = pd.read_csv(
        "junctions.csv"
    )

    junction_lookup = {}

    for _, row in junctions.iterrows():

        try:

            j_id = int(
                row["j_id"]
            )

            junction_lookup[j_id] = {

                "lat":
                    float(row["j_lat"]),

                "lon":
                    float(row["j_lon"]),

                "j_id":
                    j_id
            }

        except (
            ValueError,
            TypeError
        ):

            continue


    # --------------------------------------------------------
    # LOAD OSM CONNECTION GEOMETRY
    # --------------------------------------------------------

    geometry_lookup = {}

    try:

        geometry_df = pd.read_csv(
            "connection_geometry.csv"
        )

        for _, row in geometry_df.iterrows():

            try:

                c_id = int(
                    row["c_id"]
                )

                geometry_lookup[c_id] = json.loads(
                    row["geometry"]
                )

            except (
                ValueError,
                TypeError,
                json.JSONDecodeError
            ):

                continue

    except FileNotFoundError:

        geometry_lookup = {}


    # --------------------------------------------------------
    # GET ROUTE SEGMENTS
    # --------------------------------------------------------

    route_details = result.get(
        "route_details",
        []
    )

    if isinstance(
        route_details,
        pd.DataFrame
    ):

        route_details = (
            route_details
            .replace(
                {float("nan"): None}
            )
            .to_dict(
                orient="records"
            )
        )


    # --------------------------------------------------------
    # STITCH ALL OSM NODES
    # --------------------------------------------------------

    route_coordinates = []


    def append_point(
        point
    ):

        if not point:
            return

        try:

            lat = float(
                point["lat"]
            )

            lon = float(
                point["lon"]
            )

        except (
            KeyError,
            TypeError,
            ValueError
        ):

            return

        if not route_coordinates:

            route_coordinates.append({

                "lat": lat,

                "lon": lon

            })

            return


        previous = route_coordinates[-1]

        if (
            abs(
                previous["lat"] - lat
            ) > 1e-10
            or
            abs(
                previous["lon"] - lon
            ) > 1e-10
        ):

            route_coordinates.append({

                "lat": lat,

                "lon": lon

            })


    for segment in route_details:

        try:

            c_id = int(
                segment["c_id"]
            )

        except (
            KeyError,
            TypeError,
            ValueError
        ):

            continue


        geometry = geometry_lookup.get(
            c_id
        )


        if geometry:

            for point in geometry:

                append_point(
                    point
                )

        else:

            # Fallback for a connection whose geometry
            # could not be generated.
            #
            # This keeps the website working instead of
            # dropping the route completely.

            try:

                append_point(
                    junction_lookup.get(
                        int(segment["from"])
                    )
                )

                append_point(
                    junction_lookup.get(
                        int(segment["to"])
                    )
                )

            except (
                KeyError,
                TypeError,
                ValueError
            ):

                continue


    # Final fallback: if no connection geometry exists,
    # return the old junction-based route.
    if len(route_coordinates) < 2:

        for j_id in junction_path:

            try:

                j_id = int(
                    j_id
                )

            except (
                ValueError,
                TypeError
            ):

                continue

            append_point(
                junction_lookup.get(
                    j_id
                )
            )


    # --------------------------------------------------------
    # Start / destination
    # --------------------------------------------------------

    start = {

        "name":
            str(result["start"]),

        "junction":
            int(result["start_junction"])
    }


    destination = {

        "name":
            str(result["destination"]),

        "junction":
            int(result["destination_junction"])
    }


    # Get actual coordinates from landmarks

    start_rows = landmarks[
        landmarks["name"].astype(str).str.lower()
        ==
        str(result["start"]).lower()
    ]

    destination_rows = landmarks[
        landmarks["name"].astype(str).str.lower()
        ==
        str(result["destination"]).lower()
    ]


    if not start_rows.empty:

        row = start_rows.iloc[0]

        start["latitude"] = float(
            row["latitude"]
        )

        start["longitude"] = float(
            row["longitude"]
        )


    if not destination_rows.empty:

        row = destination_rows.iloc[0]

        destination["latitude"] = float(
            row["latitude"]
        )

        destination["longitude"] = float(
            row["longitude"]
        )


    return {

        "start":
            start,

        "destination":
            destination,

        "distance_km":
            round(
                float(result["distance_km"]),
                2
            ),

        "time_minutes":
            round(
                float(result["time_min"]),
                2
            ),

        "time_seconds":
            round(
                float(result["time_sec"]),
                2
            ),

        "junction_count":
            len(junction_path),

        "route_coordinates":
            route_coordinates,

        "route_details":
            route_details,

        "predicted_traffic":
            get_route_traffic(result)
    }


# ============================================================
# ROUTE API
# ============================================================

@app.route(
    "/api/route",
    methods=["POST"]
)
def calculate_route():

    try:

        data = request.get_json(
            silent=True
        )

        if not data:

            return jsonify({

                "success": False,

                "error":
                    "No route request was received."

            }), 400


        # ----------------------------------------------------
        # INPUTS
        # ----------------------------------------------------

        start = str(
            data.get(
                "start",
                ""
            )
        ).strip()


        destination = str(
            data.get(
                "destination",
                ""
            )
        ).strip()


        if not start:

            return jsonify({

                "success": False,

                "error":
                    "Starting landmark is required."

            }), 400


        if not destination:

            return jsonify({

                "success": False,

                "error":
                    "Destination landmark is required."

            }), 400


        if start == destination:

            return jsonify({

                "success": False,

                "error":
                    "Start and destination "
                    "must be different."

            }), 400


        # ----------------------------------------------------
        # DATE / TIME
        # ----------------------------------------------------

        route_datetime = get_route_datetime(
            data
        )


        # ----------------------------------------------------
        # RUN NEW ROUTE OPTIMIZER
        #
        # No manual traffic is passed.
        #
        # route_optimizer.py:
        #
        # current/specified datetime
        #       ↓
        # traffic_model.pkl
        #       ↓
        # predicted traffic
        #       ↓
        # best_model.pkl
        #       ↓
        # predicted duration
        #       ↓
        # Dijkstra
        # ----------------------------------------------------

        result = find_route(

            start_name=start,

            destination_name=destination,

            route_datetime=route_datetime
        )


        # ----------------------------------------------------
        # CONVERT TO JSON-SAFE DATA
        # ----------------------------------------------------

        result_json = serialize_result(
            result
        )


        return jsonify({

            "success":
                True,

            "result":
                result_json

        })


    except Exception as e:

        print(
            "\nAPI ERROR:",
            repr(e)
        )

        return jsonify({

            "success":
                False,

            "error":
                str(e)

        }), 500


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    app.run(
        debug=True
    )