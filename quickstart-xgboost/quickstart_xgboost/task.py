import pandas as pd
import xgboost as xgb
import numpy as np

def load_data(partition_id: int, num_partitions: int):
    # Manual file list for your 6 clients
    files = [
        "wheat12_features.csv", "wheat22_features.csv", "wheat32_features.csv",
        "wheat42_features.csv", "wheat52_features.csv", "wheat62_features.csv"
    ]
    
    file_path = files[partition_id]
    df = pd.read_csv(file_path)
    
    # 🔹 RANDOMIZATION: Shuffle data once per client
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]
    
    # 🔹 LOG TRANSFORMATION: Training happens on log scale
    y_log = np.log1p(y)
    
    split_idx = int(len(df) * 0.8)
    X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train_log, y_val_log = y_log.iloc[:split_idx], y_log.iloc[split_idx:]
    
    # Keep original labels for inverse-log MAE calculation
    y_train_orig, y_val_orig = y.iloc[:split_idx].values, y.iloc[split_idx:].values
    
    train_dmatrix = xgb.DMatrix(X_train, label=y_train_log)
    valid_dmatrix = xgb.DMatrix(X_val, label=y_val_log)
    
    return train_dmatrix, valid_dmatrix, y_train_orig, y_val_orig, len(X_train), len(X_val)

def replace_keys(input_dict, match="-", target="_"):
    new_dict = {}
    for key, value in input_dict.items():
        new_key = key.replace(match, target)
        if isinstance(value, dict):
            new_dict[new_key] = replace_keys(value, match, target)
        else:
            new_dict[new_key] = value
    return new_dict