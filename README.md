# SpotGuard AI — Campus Lost-Item Hotspot Predictor

An end-to-end spatiotemporal machine learning system that predicts high-risk lost-item zones across a campus by time of day, day of week, weather conditions, and academic calendar surges (exam weeks and major events). Built with 100% free, open-source Python libraries and zero external API keys.

## Overview

Rather than reacting after belongings go missing, SpotGuard AI analyzes historical incident logs, foot-traffic patterns, and environmental context to forecast **zone-level risk scores (0–100)** and **most likely misplaced item categories**. Operations teams can simulate upcoming shifts to prioritize roving sweeps, digital reminders, and lost-and-found desk staffing.

## Key Features

- **Spatiotemporal Risk Forecasting (`GradientBoostingRegressor`):** Models incident intensity across all campus zones and 4-hour operational shifts while accounting for weekday/weekend traffic, weather shifts, exam weeks, and campus events.
- **At-Risk Item Category Classifier (`RandomForestClassifier`):** Predicts which category (electronics, ID cards/wallets, bottles, books, keys, or bags/umbrellas) is most likely to be left behind in each zone.
- **Interactive Spatial Hotspot Map:** Visualizes predicted hotspot risk bubbles across campus coordinates alongside prioritized patrol dispatch recommendations.
- **Zone × Hour Density Heatmap & Recovery Analytics:** Reveals recurring daily bottleneck hours, seasonal spikes, and category-level recovery rates.
- **Ready-to-Run Dataset Included:** Ships with 1,500+ realistic spatiotemporal incident records (`data/campus_lost_incidents.csv`) and zone metadata (`data/campus_zones.json`).

## Tech Stack

- **Frontend & Visualization:** Streamlit, Plotly (Mapbox Scatter & Interactive Heatmaps)
- **Machine Learning:** scikit-learn (`GradientBoostingRegressor`, `RandomForestClassifier`, `ColumnTransformer`), NumPy
- **Data Processing:** Pandas, JSON, CSV

## Project Structure

```text
campus_lost_item_hotspot_predictor/
├── app.py                          # Main Streamlit dashboard & scenario simulator
├── predictor_engine.py             # Spatiotemporal feature engineering & ML pipelines
├── requirements.txt                # Open-source Python dependencies
├── README.md                       # Project documentation
└── data/
    ├── campus_lost_incidents.csv   # Historical spatiotemporal lost-item incident dataset
    └── campus_zones.json           # Campus zone coordinates, capacities & peak hours
```

## Setup & Run Instructions

1. **Extract the archive and navigate into the project directory:**
   ```bash
   unzip campus_lost_item_hotspot_predictor.zip
   cd campus_lost_item_hotspot_predictor
   ```

2. **Create a virtual environment (recommended) and install dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate        # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Launch the Streamlit application:**
   ```bash
   streamlit run app.py
   ```

4. Open the local URL shown in your terminal (typically `http://localhost:8501`).
