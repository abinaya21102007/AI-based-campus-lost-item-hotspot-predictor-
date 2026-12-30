"""
predictor_engine.py
Builds a spatiotemporal machine learning pipeline for predicting Campus Lost-Item
Hotspot Risk and High-Probability Item Categories across campus zones using
100% open-source libraries (scikit-learn, NumPy, Pandas).
"""

import json
import os
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score
from sklearn.model_selection import train_test_split


DAY_MAP = {
    "Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3,
    "Friday": 4, "Saturday": 5, "Sunday": 6,
}


class CampusHotspotPredictor:
    """
    Trains two coordinated ML models from historical campus lost-item logs:
      1. Hotspot Risk Regressor: Predicts expected incident intensity & normalized
         risk score (0–100) for every (zone, hour, day_of_week, weather, exam/event) context.
      2. Category Classifier: Predicts the most likely lost item category for a given
         zone and temporal context to guide targeted patrol & signage alerts.
    """

    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        self.incidents_df = pd.read_csv(os.path.join(data_dir, "campus_lost_incidents.csv"))
        with open(os.path.join(data_dir, "campus_zones.json"), "r", encoding="utf-8") as f:
            self.zones = json.load(f)
        self.zones_df = pd.DataFrame(self.zones)

        self.risk_pipeline = None
        self.cat_pipeline = None
        self.metrics: Dict[str, float] = {}
        self.max_predicted_rate = 1.0
        self.train_models()

    def _build_spatiotemporal_grid(self) -> pd.DataFrame:
        """
        Aggregates raw incident logs into a complete (zone_id x date x time_slot) panel
        including zero-incident periods so the regressor learns true base vs. surge rates.
        """
        df = self.incidents_df.copy()
        # Group hours into 4-hour operational shifts (Morning, Midday, Afternoon, Evening)
        df["shift"] = pd.cut(
            df["hour"],
            bins=[6, 10, 14, 18, 23],
            labels=["Morning (07-10)", "Midday (11-14)", "Afternoon (15-18)", "Evening (19-22)"],
        ).astype(str)

        daily_meta = (
            df[["date", "day_of_week", "is_weekend", "is_exam_week", "is_event_day", "weather"]]
            .drop_duplicates(subset=["date"])
        )

        # Sample a representative grid of dates x zones x shifts
        shifts = ["Morning (07-10)", "Midday (11-14)", "Afternoon (15-18)", "Evening (19-22)"]
        grid_rows = []
        for _, drow in daily_meta.iterrows():
            for z in self.zones:
                for sh in shifts:
                    grid_rows.append({
                        "date": drow["date"],
                        "day_of_week": drow["day_of_week"],
                        "is_weekend": int(drow["is_weekend"]),
                        "is_exam_week": int(drow["is_exam_week"]),
                        "is_event_day": int(drow["is_event_day"]),
                        "weather": drow["weather"],
                        "zone_id": z["zone_id"],
                        "zone_name": z["zone_name"],
                        "zone_type": z["zone_type"],
                        "base_traffic": z["base_traffic"],
                        "has_seating": z["has_seating"],
                        "shift": sh,
                    })

        grid_df = pd.DataFrame(grid_rows)
        counts = (
            df.groupby(["date", "zone_id", "shift"])
            .size()
            .reset_index(name="incident_count")
        )
        panel = grid_df.merge(counts, on=["date", "zone_id", "shift"], how="left")
        panel["incident_count"] = panel["incident_count"].fillna(0.0)
        return panel

    def train_models(self):
        """Fits both the Hotspot Intensity Regressor and Category Predictor."""
        panel = self._build_spatiotemporal_grid()

        feature_cols = [
            "zone_id", "zone_type", "shift", "day_of_week", "weather",
            "is_weekend", "is_exam_week", "is_event_day", "base_traffic", "has_seating",
        ]
        X = panel[feature_cols]
        y = panel["incident_count"].to_numpy()

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        cat_features = ["zone_id", "zone_type", "shift", "day_of_week", "weather"]
        num_features = ["is_weekend", "is_exam_week", "is_event_day", "base_traffic", "has_seating"]

        preprocessor = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
            ("num", StandardScaler(), num_features),
        ])

        self.risk_pipeline = Pipeline([
            ("prep", preprocessor),
            ("reg", GradientBoostingRegressor(n_estimators=160, max_depth=4, learning_rate=0.07, random_state=42)),
        ])
        self.risk_pipeline.fit(X_train, y_train)
        preds = np.clip(self.risk_pipeline.predict(X_test), 0.0, None)

        # Calibrate 0–100 risk index scale from 98th percentile of predicted rates
        all_preds = np.clip(self.risk_pipeline.predict(X), 0.0, None)
        self.max_predicted_rate = float(np.percentile(all_preds, 98)) or 1.0

        # Train secondary classifier to predict most likely lost item category
        df_inc = self.incidents_df.copy()
        df_inc["shift"] = pd.cut(
            df_inc["hour"],
            bins=[6, 10, 14, 18, 23],
            labels=["Morning (07-10)", "Midday (11-14)", "Afternoon (15-18)", "Evening (19-22)"],
        ).astype(str)

        cat_X_cols = ["zone_id", "zone_type", "shift", "weather", "is_weekend", "is_exam_week"]
        Xc = df_inc[cat_X_cols]
        yc = df_inc["item_category"]
        Xc_train, Xc_test, yc_train, yc_test = train_test_split(Xc, yc, test_size=0.2, random_state=42, stratify=yc)

        cat_prep = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["zone_id", "zone_type", "shift", "weather"]),
            ("num", "passthrough", ["is_weekend", "is_exam_week"]),
        ])
        self.cat_pipeline = Pipeline([
            ("prep", cat_prep),
            ("clf", RandomForestClassifier(n_estimators=150, random_state=42)),
        ])
        self.cat_pipeline.fit(Xc_train, yc_train)

        self.metrics = {
            "mae": round(float(mean_absolute_error(y_test, preds)), 3),
            "r2": round(float(r2_score(y_test, preds)), 3),
            "cat_acc": round(float(accuracy_score(yc_test, self.cat_pipeline.predict(Xc_test))) * 100, 1),
            "total_incidents": len(self.incidents_df),
            "recovery_rate": round(float(self.incidents_df["recovered"].mean()) * 100, 1),
        }

    def predict_zone_hotspots(
        self,
        day_of_week: str,
        shift: str,
        weather: str,
        is_exam_week: bool,
        is_event_day: bool,
    ) -> pd.DataFrame:
        """Scores all campus zones for the chosen operational scenario and recommends patrol actions."""
        is_weekend = 1 if day_of_week in ("Saturday", "Sunday") else 0
        query_rows = []
        for z in self.zones:
            query_rows.append({
                "zone_id": z["zone_id"],
                "zone_name": z["zone_name"],
                "zone_type": z["zone_type"],
                "lat": z["lat"],
                "lon": z["lon"],
                "shift": shift,
                "day_of_week": day_of_week,
                "weather": weather,
                "is_weekend": is_weekend,
                "is_exam_week": int(is_exam_week),
                "is_event_day": int(is_event_day),
                "base_traffic": z["base_traffic"],
                "has_seating": z["has_seating"],
            })

        q_df = pd.DataFrame(query_rows)
        raw_rate = np.clip(self.risk_pipeline.predict(q_df), 0.01, None)
        risk_scores = np.clip((raw_rate / self.max_predicted_rate) * 85.0, 5.0, 99.0)

        top_categories = self.cat_pipeline.predict(
            q_df[["zone_id", "zone_type", "shift", "weather", "is_weekend", "is_exam_week"]]
        )
        cat_probs = np.max(
            self.cat_pipeline.predict_proba(
                q_df[["zone_id", "zone_type", "shift", "weather", "is_weekend", "is_exam_week"]]
            ),
            axis=1,
        )

        q_df["expected_incidents"] = np.round(raw_rate, 2)
        q_df["risk_score"] = np.round(risk_scores, 1)
        q_df["top_item_risk"] = top_categories
        q_df["category_prob"] = np.round(cat_probs * 100, 1)

        def classify_tier(score: float) -> Tuple[str, str]:
            if score >= 70:
                return "Critical Hotspot", "Deploy roving lost-and-found sweep + digital reminder alert"
            elif score >= 45:
                return "Elevated Risk", "Increase desk check-ins at shift changeover"
            return "Normal Baseline", "Standard passive collection box monitoring"

        tiers_actions = [classify_tier(s) for s in q_df["risk_score"]]
        q_df["risk_tier"] = [t[0] for t in tiers_actions]
        q_df["recommended_action"] = [t[1] for t in tiers_actions]

        return q_df.sort_values(by="risk_score", ascending=False).reset_index(drop=True)
