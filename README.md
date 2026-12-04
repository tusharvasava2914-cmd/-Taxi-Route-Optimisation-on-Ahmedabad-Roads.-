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
