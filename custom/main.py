from data_preprocessing import Data_Preprocessing, One_Hot_Encoding, Feature_Scaling
from polynomial_reg import PolynomialRegression, GeneratePolynomialFeatures
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

def plot_xy(x, y, y_pred, numeric_cols):
    for i, col in enumerate(numeric_cols):
        plt.figure(figsize=(10, 6))
        plt.scatter(x[:, i], y, color='blue', alpha=0.5, label='Actual Data')
        plt.scatter(x[:, i], y_pred, color='red', alpha=0.1, label='Predicted Data')
        plt.xlabel(col)
        plt.ylabel('CO2 Emissions (g/km)')
        plt.title(f'{col} vs CO2 Emissions')
        plt.legend()
        plt.show()
    return

if __name__ == "__main__":
    # step 1: get dataframe
    data_getter = Data_Preprocessing()
    df = data_getter.get_df('../data/CO2 Emissions_Canada.csv')
    print("DataFrame loaded successfully with shape:", df.shape)

    # step 1.1: remove unwanted columns
    df = data_getter.remove_columns(df, ['Fuel Consumption City (L/100 km)', 'Fuel Consumption Hwy (L/100 km)', 'Fuel Consumption Comb (L/100 km)', 'Fuel Consumption Comb (mpg)'])

    # step 2: identify non-numeric and numeric columns and target
    non_numeric_cols = data_getter.non_numeric_columns(df)
    print("Non-numeric columns:", non_numeric_cols)
    numeric_cols = data_getter.numeric_columns(df)
    print("Numeric columns:", numeric_cols)
    target = 'CO2 Emissions(g/km)'

    # step 3: one-hot encode the df
    ohe = One_Hot_Encoding()
    encoded_df = ohe.get_encoded(df, non_numeric_cols)
    print("Encoded DataFrame shape:", encoded_df.shape)

    # step 4: get x, y
    x_unscaled_num = encoded_df[numeric_cols].values
    y = data_getter.get_y(encoded_df, target).values.reshape(-1, 1)

    # step 5: feature scaling
    fs = Feature_Scaling()
    fs.fit(x_unscaled_num)
    X_num = fs.transform(x_unscaled_num)
    print("Scaled numeric features shape:", X_num.shape)

    # step 6: combine scaled numeric and one-hot encoded categorical data
    X_cat = encoded_df.drop(columns=numeric_cols + [target]).values
    X = np.hstack((X_num, X_cat))

    # step 7: add bias term
    X = np.hstack((np.ones((X.shape[0], 1)), X)) # will be used later for linear regression
    print("Final feature set shape (with bias term):", X.shape)

    # both X and X_num are important 
    # step 8: generate polynomial features for numeric data
    gpf = GeneratePolynomialFeatures()
    X_poly_num = gpf.generate_polynomial_features(X_num, degree=2)
    print("Polynomial features shape:", X_poly_num.shape)

    # step 9: combine polynomial numeric features with categorical features
    X_final = np.hstack((X_poly_num, X_cat))
    print("Final feature set shape (with polynomial features):", X_final.shape)

    # step 9.1: Split data using same indices for all features
    indices = np.arange(len(X_final))
    train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=42)

    # Split all data using these indices
    X_train = X_final[train_idx]
    X_test = X_final[test_idx]
    X_train_num = X_num[train_idx]
    X_test_num = X_num[test_idx]
    y_train = y[train_idx]
    y_test = y[test_idx]

    print("Training set shape:", X_train.shape, y_train.shape)

    # step 10: train models
    print("="*60)
    print("------Training Polynomial Regression Model-------")
    pr = PolynomialRegression(learning_rate=0.01, iterations=10000, lembda_reg=0.1, reg_type='L2', eita=0.001)
    # l1= lasso, l2=ridge
    pr.fit(X_train, y_train)
    print("Model trained successfully.")
    print("="*60)

    # step 11: Predictions and evaluation
    y_pred = pr.predict(X_train)
    r2_score = pr.r2_score(y_train, y_pred)
    print("\nR2 Score on training data:", r2_score)

    pr.plot_cost()

    # Plot training data
    # plot_xy(X_train_num, y_train, y_pred, numeric_cols)
    
    # step 12: test data evaluation
    print("="*60)
    print("\n------Evaluating on test data-------")
    y_test_pred = pr.predict(X_test)
    r2_test_score = pr.r2_score(y_test, y_test_pred)
    print("\nR2 Score on test data:", r2_test_score)

    # Use the matching test data
    # plot_xy(X_test_num, y_test, y_test_pred, numeric_cols)

    # step 13: (additional step) test linear regression for comparison
    # print("\n------Training Linear Regression for comparison-------")
    # lr = PolynomialRegression(learning_rate=0.01, iterations=1000, lembda_reg=0.0, reg_type='L2', eita=0.001)
    # # split X for linear regression
    # lr_indices = np.arange(len(X))
    # lr_train_idx, lr_test_idx = train_test_split(lr_indices, test_size=0.2, random_state=42)
    # X_lr_train = X[lr_train_idx]
    # x_num_lr_train = X_num[lr_train_idx]
    # y_lr_train = y[lr_train_idx]
    # x_lr_test = X[lr_test_idx]
    # x_num_lr_test = X_num[lr_test_idx]
    # y_lr_test = y[lr_test_idx]
    # lr.fit(X_lr_train, y_lr_train)
    
    # print("Linear Regression Model trained successfully.")
    # y_lr_pred = lr.predict(X_lr_train)
    # r2_lr_score = lr.r2_score(y_lr_train, y_lr_pred)
    
    # print("R2 Score on training data (Linear Regression):", r2_lr_score)
    
    # lr.plot_cost()
    # plot_xy(x_num_lr_train, y_lr_train, y_lr_pred, numeric_cols)










