import torch as t
import torch.nn.functional as func
import pandas as pd
import numpy as np


class DataHandler():
    def __init__(self, grader):
        self.data = pd.DataFrame()
        self.grader = grader

    def read(self, path):
        self.data = self.preprocess(pd.read_csv(path))

    def preprocess(self, df, main_column="datetime"):
        print("Removing duplicates...", end='')
        df = df.drop_duplicates()
        df = df.drop_duplicates(subset=[main_column])
        print("OK!")

        print("Forming custom demand...", end='')
        df["demand"] = df.apply(self.grader, axis=1)
        print("OK!")

        print("Normalizing data...", end='')
        df = self.minmaxNorm(df)
        print("OK!")


        print("Shuffling...", end='')
        df = df.sample(frac=1).reset_index(drop=True)
        df.drop(df.columns[0], axis=1)
        print("OK!")
        return df

    def get(self):
        return self.data

    def minmaxNorm(self, df: pd.DataFrame) -> pd.DataFrame:
        
        if not hasattr(self, '_norm_cache'):
            self._norm_cache = {}
        
        df_norm = df.copy()
        
        for col in df.columns:
            if col == "demand":
                continue
                
            if not pd.api.types.is_numeric_dtype(df[col]):
                continue
                
            if col in self._norm_cache:
                min_val, max_val = self._norm_cache[col]
            else:
                min_val, max_val = df[col].min(), df[col].max()

            self._norm_cache[col] = (min_val, max_val)
            
            df_norm[col] = (df[col] - min_val) / (max_val - min_val)
            df_norm[col] = df_norm[col].round(3)
        
        return df_norm
