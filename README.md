# 🚕 Taxi Route Optimisation on Ahmedabad Roads

An intelligent road-network and taxi route optimisation project focused on Ahmedabad, Gujarat, India.

## 📌 Project Overview

This project focuses on analysing Ahmedabad's road network and developing a system for taxi route optimisation using road-network data, Python programming and machine learning.

The project includes road geometry processing, junction identification, landmark mapping, traffic datasets and route optimisation components.
## 🏗️ System Architecture

The following diagram illustrates the overall architecture of the
Taxi Route Optimisation system.

![System Architecture](architecture/system-architecture.png)
## 🖥️ Application Screenshots

### Main Dashboard

![Taxi Route Optimisation Dashboard](screenshots/dashboard.png)

### Optimised Route Results

![Optimised Taxi Route](screenshots/route-results.png)

## 🎯 Project Objectives

- Analyse Ahmedabad's road network.
- Process road connections and junction information.
- Integrate landmarks with the road network.
- Develop route optimisation functionality.
- Explore machine learning models for road and traffic-related analysis.
- Present route information through a web application.

## ⚙️ Technologies and Tools

- **Programming:** Python
- **Data Processing:** Pandas, CSV
- **Machine Learning:** Python-based ML models
- **Geospatial Data:** OpenStreetMap
- **Frontend:** HTML, CSS, JavaScript
- **Backend:** Python

## ✨ Project Components

| Component | Description |
|---|---|
| Road Network | Road and connection data processing |
| Junction Analysis | Junction identification and processing |
| Landmark Mapping | Landmark and junction association |
| Traffic Data | Traffic dataset processing |
| Route Optimisation | Route calculation and optimisation |
| Machine Learning | Trained model and prediction components |
| Web Application | Application interface and route presentation |
## 🧠 Algorithms and Machine Learning Methodology

### 1. Route Optimisation – Dijkstra's Algorithm

The project represents Ahmedabad's road network as a weighted graph using NetworkX.

- **Nodes:** Represent road junctions.
- **Edges:** Represent connections between road junctions.
- **Edge weights:** Represent predicted travel duration in seconds.
- **Pathfinding:** NetworkX's `shortest_path()` function calculates the minimum-weight route between the selected starting and destination junctions.

The routing engine uses predicted travel duration as the optimisation weight rather than simply selecting the shortest geographical distance.

**Route optimisation workflow:**

1. Identify the starting and destination landmarks.
2. Map both landmarks to their associated road junctions.
3. Construct a weighted road network.
4. Assign predicted travel duration to road connections.
5. Calculate the minimum-cost path.
6. Calculate total distance and estimated travel time.
7. Display the optimised route on the interactive map.

### 2. Machine Learning Models

The project implements two separate regression tasks:

**A. Travel-Time Prediction**

Target variable: `duration_sec`

Models evaluated:
- Random Forest Regressor
- Histogram Gradient Boosting Regressor

The models estimate travel duration using the available dataset features.

The best-performing model is selected based on Root Mean Squared Error (RMSE) and saved as `best_model.pkl`.

**B. Traffic Prediction**

Target variable: `traffic`

The traffic model uses available input features such as:
- Hour of the day
- Day of the week
- Road type

The traffic prediction is restricted to a scale of 0–10.

Models evaluated:
- Random Forest Regressor
- Histogram Gradient Boosting Regressor

The selected model and its feature information are saved in `traffic_model.pkl`.

### 3. Model Training and Evaluation

The training pipeline includes:

1. Loading the dataset using Pandas.
2. Sampling up to 200,000 records.
3. Removing identifier columns and missing values.
4. Splitting the data into training (80%) and testing (20%) sets.
5. Training and evaluating regression models.
6. Comparing model performance.
7. Saving the best-performing models using Joblib.

**Evaluation metrics:**

| Metric | Purpose |
|---|---|
| MAE | Mean Absolute Error |
| RMSE | Root Mean Squared Error |
| R² | Coefficient of Determination |

### 4. Model Files

| File | Purpose |
|---|---|
| `best_model.pkl` | Travel-time prediction model |
| `traffic_model.pkl` | Traffic prediction model |
| `model_comparison.csv` | Travel-time model comparison |
| `traffic_model_comparison.csv` | Traffic model comparison |
| `feature_importance.csv` | Travel-time feature importance |

### 5. Combined Optimisation Approach

The project combines machine learning and graph-based pathfinding.

Machine learning estimates travel duration and traffic conditions, while the weighted graph algorithm uses predicted travel duration to identify an efficient route.

This approach combines predictive modelling with graph-based route optimisation for Ahmedabad's road network.

## 📂 Project Structure

```text
DS_009_021/
│
├── app.py
├── best_model.pkl
├── traffic_model.pkl
│
├── build_road_geometry.py
├── check_network.py
├── dataset.py
├── filtered_dataset.py
├── landmarks.py
├── landmarks_filter.py
├── model_training.py
├── route_engine.py
├── route_optimizer.py
├── route_map.py
│
├── connections.csv
├── junctions.csv
├── landmarks.csv
├── roads.csv
├── traffic.csv
├── ml_dataset.csv
│
├── western-zone-260721.osm.pbf
│
├── static/
│   ├── script.js
│   └── style.css
│
└── templates/
    └── index.html
```

## 🗺️ Geographic Data

The project includes OpenStreetMap road-network data in PBF format and associated datasets for road connections, junctions, landmarks and traffic.

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/tusharvasava2914-cmd/-Taxi-Route-Optimisation-on-Ahmedabad-Roads.-.git
```

### 2. Enter the project directory

```bash
cd -Taxi-Route-Optimisation-on-Ahmedabad-Roads.-
```

### 3. Install dependencies

Install the Python packages required by the project. See the project's dependency list or requirements file.

### 4. Run the application

```bash
python app.py
```

## 📊 Datasets and Machine Learning

The repository includes CSV datasets, trained model files and OpenStreetMap geographic data.

The model training and route processing scripts are included for further examination and development.

## 🔮 Future Improvements

- Improve route optimisation accuracy.
- Integrate real-time traffic information.
- Enhance map visualisation.
- Improve prediction performance.
- Develop a more interactive user interface.
- Evaluate alternative route optimisation algorithms.

## 👨‍💻 Author

**Tushar Vasava**

GitHub: [@tusharvasava2914-cmd](https://github.com/tusharvasava2914-cmd)

---

⭐ If you find this project interesting, consider giving the repository a star!
