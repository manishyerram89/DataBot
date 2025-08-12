from typing import Optional
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

class DataTools:
    def __init__(self, df: pd.DataFrame):
        self.df = df

    def show_info(self):
        rows, cols = self.df.shape
        missing = self.df.isna().sum().to_dict()
        return {"shape": (rows, cols), "missing_by_column": missing, "head": self.df.head(5).to_dict(orient="records")}

    def drop_duplicates(self):
        before = len(self.df)
        self.df = self.df.drop_duplicates()
        return {"dropped": before - len(self.df)}

    def impute_missing(self, column: Optional[str] = None, strategy: str = "median"):
        if strategy not in {"mean","median","most_frequent"} and strategy != "mode":
            strategy = "median"
        if strategy == "mode":
            strategy = "most_frequent"
        if column:
            imputer = SimpleImputer(strategy=strategy)
            self.df[[column]] = imputer.fit_transform(self.df[[column]])
        else:
            # numeric-only impute
            num_cols = self.df.select_dtypes(include="number").columns
            if len(num_cols) > 0:
                imputer = SimpleImputer(strategy=strategy)
                self.df[num_cols] = imputer.fit_transform(self.df[num_cols])
        return {"imputed": column or "numeric_all", "strategy": strategy}

    def remove_outliers(self, column: Optional[str] = None, k: float = 1.5):
        if column is None:
            # apply to numeric columns
            cols = self.df.select_dtypes(include="number").columns
        else:
            cols = [column]
        before = len(self.df)
        for c in cols:
            q1 = self.df[c].quantile(0.25)
            q3 = self.df[c].quantile(0.75)
            iqr = q3 - q1
            lo, hi = q1 - k*iqr, q3 + k*iqr
            self.df = self.df[(self.df[c] >= lo) & (self.df[c] <= hi) | self.df[c].isna()]
        return {"removed": before - len(self.df), "columns": list(cols)}

    def standardize(self, column: str):
        scaler = StandardScaler()
        self.df[[column]] = scaler.fit_transform(self.df[[column]])
        return {"standardized": column}

    def encode_categorical(self, column: str):
        self.df[column] = self.df[column].astype("category").cat.codes.replace({-1: None})
        return {"encoded": column}

    def save_csv(self, path: str = "cleaned.csv"):
        self.df.to_csv(path, index=False)
        return {"saved_to": path}
