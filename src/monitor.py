import pandas as pd
import numpy as np
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, TargetDriftPreset
import os

def check_drift():
    # 1. Reference Data (The data we trained on)
    reference_data = pd.DataFrame({
        "text_length": [10, 15, 20, 12, 18, 25, 14, 16],
        "sentiment_score": [0.9, 0.8, 0.95, 0.1, 0.2, 0.05, 0.5, 0.6]
    })
    
    # 2. Current Data (Simulating new production data with different characteristics)
    # We'll simulate drift by making texts much longer and scores more neutral
    current_data = pd.DataFrame({
        "text_length": [100, 150, 120, 130, 140, 110, 125, 135],
        "sentiment_score": [0.5, 0.55, 0.45, 0.51, 0.49, 0.52, 0.48, 0.5]
    })
    
    # 3. Create Evidently Report
    report = Report(metrics=[
        DataDriftPreset(),
        TargetDriftPreset(),
    ])
    
    report.run(reference_data=reference_data, current_data=current_data)
    
    # 4. Save results
    if not os.path.exists("reports"):
        os.makedirs("reports")
    
    report.save_html("reports/drift_report.html")
    print("Drift report generated: reports/drift_report.html")

if __name__ == "__main__":
    check_drift()
