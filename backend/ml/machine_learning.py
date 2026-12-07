import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

def run_clustering(df,selected_columns,n_clusters=3):

    if not selected_columns:
        raise ValueError("No columns selected for clustering.") 


    numeric_data = df[selected_columns].apply(pd.to_numeric, errors='coerce')

    numeric_data = numeric_data.replace([np.inf,-np.inf],np.nan)

    valid_mask = numeric_data.notna().all(axis=1)

    valid_data = numeric_data.loc[valid_mask]

    if len(valid_data) < n_clusters:
        
        raise ValueError(f"Not enough valid data points for the specified number of clusters ({n_clusters}).")

    #Scale the data

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(valid_data)

    #Run KMeans clustering

    kmeans = KMeans(n_clusters= n_clusters, random_state=42,n_init=10)

    #Train the model
    cluster_labels = kmeans.fit_predict(scaled_data)

    result = df.loc[valid_mask].copy()
    result['Cluster'] = cluster_labels

    score = None

    if len(set(cluster_labels)) > 1:
        score = silhouette_score(scaled_data, cluster_labels)

    cluster_cuonts = result['Cluster'].value_counts()

    return result, score, cluster_cuonts

def detect_anomalies(df,selected_columns,contamination=0.05):

    if not selected_columns:
        raise ValueError("No columns selected for anomaly detection.")

    numeric_data = df[selected_columns].apply(pd.to_numeric, errors='coerce')

    numeric_data = numeric_data.replace([np.inf,-np.inf],np.nan)

    valid_mask = numeric_data.notna().all(axis=1)

    valid_data = numeric_data.loc[valid_mask]

    if len(valid_data) < 5:
        raise ValueError(
            "At least 5 valid rows are required."
        )

    #Scale the data

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(valid_data)

    #Create isolation forest model

    model = IsolationForest(contamination=contamination, random_state=42)

    # Step 6: Train and predict
    predictions = model.fit_predict(scaled_data)

    # Step 7: Attach results
    results = df.loc[valid_mask].copy()

    results["Anomaly Status"] = [
        "Anomaly" if value == -1 else "Normal"
        for value in predictions
    ]

    results["Anomaly Score"] = model.decision_function(
        scaled_data
    )

    return results





    

