let map = null;
let routeLayer = null;
let landmarkLayer = null;
let startMarker = null;
let destinationMarker = null;

const AHMEDABAD = [23.0225, 72.5714];


// ============================================================
// HELPERS
// ============================================================

function escapeHtml(value) {
    return String(value ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
}


// ============================================================
// MAP
// ============================================================

function initializeMap() {

    map = L.map("map", {
        zoomControl: false,
        attributionControl: true
    }).setView(
        AHMEDABAD,
        12
    );

    L.tileLayer(
        "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
        {
            attribution: "&copy; OpenStreetMap contributors",
            maxZoom: 19
        }
    ).addTo(map);

    drawLandmarks();
}


// ============================================================
// LANDMARKS
// ============================================================

function drawLandmarks() {

    if (landmarkLayer) {
        map.removeLayer(landmarkLayer);
    }

    landmarkLayer = L.layerGroup();

    const landmarks = window.landmarks || [];

    landmarks.forEach(landmark => {

        const lat = Number(landmark.latitude);
        const lon = Number(landmark.longitude);

        if (
            Number.isNaN(lat) ||
            Number.isNaN(lon)
        ) {
            return;
        }

        const marker = L.circleMarker(
            [lat, lon],
            {
                radius: 4,
                color: "#ffffff",
                weight: 1.5,
                fillColor: "#f59e0b",
                fillOpacity: 0.9
            }
        );

        marker.bindPopup(
            `<strong>${escapeHtml(landmark.name)}</strong>
             <br>${escapeHtml(landmark.type || "")}`
        );

        marker.addTo(landmarkLayer);
    });

    landmarkLayer.addTo(map);
}


// ============================================================
// CLEAR ROUTE
// ============================================================

function clearRoute() {

    if (routeLayer) {
        map.removeLayer(routeLayer);
        routeLayer = null;
    }

    if (startMarker) {
        map.removeLayer(startMarker);
        startMarker = null;
    }

    if (destinationMarker) {
        map.removeLayer(destinationMarker);
        destinationMarker = null;
    }
}


// ============================================================
// DRAW ROUTE
// ============================================================

function drawRoute(result) {

    clearRoute();

    const points = result.route_coordinates || [];

    const coordinates = points
        .map(point => [
            Number(point.lat),
            Number(point.lon)
        ])
        .filter(point =>
            Number.isFinite(point[0]) &&
            Number.isFinite(point[1])
        );

    if (coordinates.length < 2) {
        showError("The optimizer returned an invalid route.");
        return;
    }

    routeLayer = L.polyline(
        coordinates,
        {
            color: "#1a73e8",
            weight: 7,
            opacity: 0.95,
            lineCap: "round",
            lineJoin: "round"
        }
    ).addTo(map);

    if (result.start) {

        startMarker = L.marker(
            [
                Number(result.start.latitude),
                Number(result.start.longitude)
            ]
        ).addTo(map);

        startMarker.bindPopup(
            `<strong>START</strong><br>
             ${escapeHtml(result.start.name)}`
        );
    }

    if (result.destination) {

        destinationMarker = L.marker(
            [
                Number(result.destination.latitude),
                Number(result.destination.longitude)
            ]
        ).addTo(map);

        destinationMarker.bindPopup(
            `<strong>DESTINATION</strong><br>
             ${escapeHtml(result.destination.name)}`
        );
    }

    map.fitBounds(
        routeLayer.getBounds(),
        {
            paddingTopLeft: [430, 110],
            paddingBottomRight: [100, 110],
            maxZoom: 15
        }
    );
}


// ============================================================
// CURRENT AHMEDABAD TIME
// ============================================================

function getCurrentAhmedabadDateTime() {

    const parts = new Intl.DateTimeFormat(
        "en-CA",
        {
            timeZone: "Asia/Kolkata",
            year: "numeric",
            month: "2-digit",
            day: "2-digit",
            hour: "2-digit",
            minute: "2-digit",
            hourCycle: "h23"
        }
    ).formatToParts(new Date());

    const values = {};

    parts.forEach(part => {
        values[part.type] = part.value;
    });

    return {
        date:
            `${values.year}-${values.month}-${values.day}`,

        time:
            `${values.hour}:${values.minute}`
    };
}


function updateDatetimeUI() {

    const current =
        document.getElementById("use-current").checked;

    const dateInput =
        document.getElementById("date");

    const timeInput =
        document.getElementById("time");

    const helper =
        document.getElementById("datetime-helper");

    if (current) {

        const now =
            getCurrentAhmedabadDateTime();

        dateInput.value = now.date;
        timeInput.value = now.time;

        dateInput.disabled = true;
        timeInput.disabled = true;

        helper.textContent =
            "Current Ahmedabad time will be used automatically.";

    } else {

        dateInput.disabled = false;
        timeInput.disabled = false;

        helper.textContent =
            "Choose the date and time for the prediction.";
    }
}


// ============================================================
// DISPLAY RESULT
// ============================================================

function displayResult(result) {

    document
        .getElementById("results")
        .classList.remove("hidden");

    document
        .getElementById("route-title")
        .textContent =
            `${result.start.name} → ${result.destination.name}`;

    document
        .getElementById("distance")
        .textContent =
            `${Number(result.distance_km).toFixed(2)} km`;

    document
        .getElementById("estimated-time")
        .textContent =
            `${Number(result.time_minutes).toFixed(1)} min`;

    const traffic =
        result.predicted_traffic;

    document
        .getElementById("traffic-result")
        .textContent =
            traffic === null ||
            traffic === undefined
                ? "—"
                : `${Number(traffic).toFixed(1)} / 10`;

    document
        .getElementById("start-name")
        .textContent =
            result.start.name;

    document
        .getElementById("destination-name")
        .textContent =
            result.destination.name;

    document
        .getElementById("start-junction")
        .textContent =
            `Junction ${result.start.junction}`;

    document
        .getElementById("destination-junction")
        .textContent =
            `Junction ${result.destination.junction}`;
}


// ============================================================
// FIND ROUTE
// ============================================================

async function findRoute() {

    const start =
        document.getElementById("start").value;

    const destination =
        document.getElementById("destination").value;

    if (!start) {
        showError("Please select a starting landmark.");
        return;
    }

    if (!destination) {
        showError("Please select a destination landmark.");
        return;
    }

    if (start === destination) {
        showError("Start and destination must be different.");
        return;
    }

    const useCurrent =
        document.getElementById("use-current").checked;

    let date;
    let time;

    if (useCurrent) {

        const current =
            getCurrentAhmedabadDateTime();

        date = current.date;
        time = current.time;

    } else {

        date =
            document.getElementById("date").value;

        time =
            document.getElementById("time").value;

        if (!date || !time) {
            showError("Please select both date and time.");
            return;
        }
    }

    hideError();
    showLoading();

    const button =
        document.getElementById("find-route");

    button.disabled = true;

    try {

        const response =
            await fetch(
                "/api/route",
                {
                    method: "POST",

                    headers: {
                        "Content-Type": "application/json"
                    },

                    body: JSON.stringify({
                        start,
                        destination,
                        date,
                        time
                    })
                }
            );

        const data =
            await response.json();

        if (!response.ok || !data.success) {

            throw new Error(
                data.error ||
                "Route calculation failed."
            );
        }

        displayResult(data.result);
        drawRoute(data.result);

    } catch (error) {

        console.error(error);
        showError(error.message);

    } finally {

        hideLoading();
        button.disabled = false;
    }
}


// ============================================================
// UI
// ============================================================

function showLoading() {
    document
        .getElementById("loading")
        .classList.remove("hidden");
}


function hideLoading() {
    document
        .getElementById("loading")
        .classList.add("hidden");
}


function showError(message) {

    const error =
        document.getElementById("error");

    error.textContent = message;

    error.classList.remove("hidden");
}


function hideError() {

    document
        .getElementById("error")
        .classList.add("hidden");
}


function closeResults() {

    document
        .getElementById("results")
        .classList.add("hidden");

    clearRoute();
}


// ============================================================
// START
// ============================================================

window.addEventListener(
    "DOMContentLoaded",
    function () {

        initializeMap();

        updateDatetimeUI();

        document
            .getElementById("use-current")
            .addEventListener(
                "change",
                updateDatetimeUI
            );

        document
            .getElementById("find-route")
            .addEventListener(
                "click",
                findRoute
            );

        document
            .getElementById("close-results")
            .addEventListener(
                "click",
                closeResults
            );

        document
            .getElementById("center-ahmedabad")
            .addEventListener(
                "click",
                function () {
                    map.setView(
                        AHMEDABAD,
                        12
                    );
                }
            );

        document
            .getElementById("toggle-landmarks")
            .addEventListener(
                "click",
                function () {

                    if (
                        landmarkLayer &&
                        map.hasLayer(landmarkLayer)
                    ) {
                        map.removeLayer(landmarkLayer);
                    } else {
                        drawLandmarks();
                    }
                }
            );
    }
);
