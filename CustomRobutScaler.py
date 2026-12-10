import json
import pandas as pd


class MyRobutScaler:
    def __init__(self):
        self.medians = None
        self.iqr = None

    def fit(self, df):
        self.medians = df.median()
        q1 = df.quantile(0.25)
        q3 = df.quantile(0.75)
        self.iqr = (q3-q1).replace(0,1.)
        return self

    def transform(self, df):
        return (df - self.medians)/(self.iqr)

    def save(self, path):
        stats = {
            "medians": self.medians.to_dict(),
            "iqr": self.iqr.to_dict()
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=4)
