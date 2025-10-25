import pandas as pd
import numpy as np

class Data_Preprocessing:
    def __init__(self):
        pass

    def get_df(self, file_path: str) -> pd.DataFrame:
        df = pd.read_csv(file_path)
        return df
    
    def remove_columns(self, df: pd.DataFrame, columns: list) -> pd.DataFrame:
        df_dropped = df.drop(columns=columns)
        return df_dropped
    
    def non_numeric_columns(self, df: pd.DataFrame) -> list:
        non_numeric_cols = df.select_dtypes(exclude=['number']).columns.tolist()
        return non_numeric_cols

    def numeric_columns(self, df: pd.DataFrame) -> list:
        numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
        return numeric_cols
    
    def get_X(self, df: pd.DataFrame, target: str) -> pd.DataFrame:
        X = df.drop(target, axis=1)
        return X
    
    def get_y(self, df: pd.DataFrame, target) -> pd.Series:
        y = df[target]  
        return y
    
class Feature_Scaling:
    def __init__(self):
        self.means = None
        self.stds = None
        return
    
    def fit(self, x: np.ndarray) -> None:
        self.means = np.mean(x, axis=0)
        self.stds = np.std(x, axis=0)
        return
    
    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.means is None or self.stds is None:
            raise ValueError("Feature_Scaling instance is not fitted yet. Call 'fit' with appropriate data before using 'transform'.")
        x_scaled = (x - self.means) / self.stds
        return x_scaled

class One_Hot_Encoding:
    def __init__(self):
        pass
    
    def get_encoded(self, df: pd.DataFrame, columns: list) -> pd.DataFrame:
        """
        One-hot encode the specified `columns` and return a new DataFrame.
        Uses pd.get_dummies and concatenates all new columns at once to avoid
        DataFrame fragmentation/performance warnings.
        """
        encoded_df = df.copy()

        # keep only columns that actually exist in the DataFrame
        cols_to_encode = [c for c in columns if c in encoded_df.columns]
        if not cols_to_encode:
            return encoded_df

        # create dummies for each column and collect them
        dummy_frames = [pd.get_dummies(encoded_df[col], prefix=col, dtype=int) for col in cols_to_encode]

        # drop original categorical columns and concat all dummies at once
        encoded_df = encoded_df.drop(columns=cols_to_encode)
        encoded_df = pd.concat([encoded_df] + dummy_frames, axis=1)

        return encoded_df

if __name__ == "__main__":
    data_getter = Data_Preprocessing()
    df = data_getter.get_df('custom\CO2 Emissions_Canada.csv')
    print("DataFrame loaded successfully with shape:", df.shape)
    print("First 5 rows:\n", df.head())
    print("Columns in the DataFrame:\n", df.columns.to_list())
    non_numeric = data_getter.non_numeric_columns(df)
    print("Columns with non-numeric values:", non_numeric)
    numeric = data_getter.numeric_columns(df)
    print("Columns with numeric values:", numeric)
    ohe = One_Hot_Encoding()
    encoded = ohe.get_encoded(df, non_numeric)
    print("One-hot encoded DataFrame shape:", encoded.shape)