from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

data_path = Path(__file__).with_name("val.parquet")
predictions_path = Path(__file__).with_name("val_predictions.csv")

data = pd.read_parquet(data_path, columns=["row_id", "clicked"]).set_index("row_id")
predictions = pd.read_csv(predictions_path).set_index("row_id")

y_true = data["clicked"]
y_predict = predictions.loc[data.index, "click_probability"]

print(roc_auc_score(y_true, y_predict))
