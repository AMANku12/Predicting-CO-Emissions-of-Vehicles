import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge, Lasso
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import warnings
warnings.filterwarnings('ignore')

class CO2EmissionPredictor:
    def __init__(self, degree=2, alpha=0.1, model_type='ridge', interaction_only=True):
        """
        Initialize the CO2 Emission Predictor
        
        Parameters:
        - degree: Degree of polynomial features
        - alpha: Regularization strength
        - model_type: 'ridge' for L2 regularization, 'lasso' for L1 regularization
        - interaction_only: If True, only interaction features are created (saves memory)
        """
        self.degree = degree
        self.alpha = alpha
        self.model_type = model_type
        self.interaction_only = interaction_only
        self.numeric_features = None
        self.model = None
        self.pipeline = None
        self.is_fitted = False
        
    def load_data(self, file_path):
        """Load dataset from CSV file"""
        self.df = pd.read_csv(file_path)
        print(f"Data loaded successfully. Shape: {self.df.shape}")
        return self.df
    
    def explore_data(self):
        """Explore basic information about the dataset"""
        print("\n=== DATA EXPLORATION ===")
        print(f"Dataset shape: {self.df.shape}")
        print(f"\nColumns: {list(self.df.columns)}")
        print(f"\nData types:\n{self.df.dtypes}")
        print(f"\nFirst 5 rows:\n{self.df.head()}")
        print(f"\nMissing values:\n{self.df.isnull().sum()}")
        
        # Identify numeric columns only (ignore categorical)
        self.numeric_features = self.df.select_dtypes(include=['number']).columns.tolist()
        categorical_features = self.df.select_dtypes(exclude=['number']).columns.tolist()
        
        print(f"\nNumeric features: {self.numeric_features}")
        print(f"Categorical features (will be ignored): {categorical_features}")
        
        return self.numeric_features, categorical_features
    
    def prepare_features(self, target_column='CO2 Emissions(g/km)'):
        """Prepare features and target variable - using ONLY numeric features"""
        if target_column in self.numeric_features:
            self.numeric_features.remove(target_column)
            
        # Use only numeric features (completely ignore categorical columns)
        self.X = self.df[self.numeric_features]
        self.y = self.df[target_column]
        
        print(f"\n=== USING ONLY NUMERIC FEATURES ===")
        print(f"Features shape: {self.X.shape}")
        print(f"Target shape: {self.y.shape}")
        print(f"Features used: {self.numeric_features}")
        
        return self.X, self.y
    
    def train_simple_model(self, test_size=0.2, random_state=42):
        """Train a simple linear model without polynomial features"""
        print("Training Simple Linear Model...")
        
        # Simple pipeline with just scaling
        if self.model_type.lower() == 'lasso':
            model = Lasso(alpha=self.alpha, max_iter=10000, random_state=42)
        else:
            model = Ridge(alpha=self.alpha, max_iter=10000, random_state=42)
        
        simple_pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', model)
        ])
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state
        )
        
        simple_pipeline.fit(X_train, y_train)
        self.is_fitted = True
        
        # Make predictions
        y_train_pred = simple_pipeline.predict(X_train)
        y_test_pred = simple_pipeline.predict(X_test)
        
        # Calculate scores
        train_score = r2_score(y_train, y_train_pred)
        test_score = r2_score(y_test, y_test_pred)
        
        print("\n=== SIMPLE LINEAR MODEL RESULTS ===")
        print(f"Training R² Score: {train_score:.4f}")
        print(f"Test R² Score: {test_score:.4f}")
        
        self.simple_pipeline = simple_pipeline
        self.results = {
            'X_train': X_train, 'X_test': X_test,
            'y_train': y_train, 'y_test': y_test,
            'y_train_pred': y_train_pred, 'y_test_pred': y_test_pred,
            'train_score': train_score, 'test_score': test_score,
            'model_type': 'Simple Linear'
        }
        
        return self.results
    
    def train_polynomial_model(self, test_size=0.2, random_state=42):
        """Train model with polynomial features"""
        print("Training Polynomial Model...")
        
        # Choose model based on regularization type
        if self.model_type.lower() == 'lasso':
            model = Lasso(alpha=self.alpha, max_iter=10000, random_state=42)
        else:
            model = Ridge(alpha=self.alpha, max_iter=10000, random_state=42)
        
        # Build pipeline with polynomial features
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('poly', PolynomialFeatures(
                degree=self.degree, 
                include_bias=False,
                interaction_only=self.interaction_only
            )),
            ('model', model)
        ])
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state
        )
        
        pipeline.fit(X_train, y_train)
        self.is_fitted = True
        
        # Make predictions
        y_train_pred = pipeline.predict(X_train)
        y_test_pred = pipeline.predict(X_test)
        
        # Calculate scores
        train_score = r2_score(y_train, y_train_pred)
        test_score = r2_score(y_test, y_test_pred)
        
        print("\n=== POLYNOMIAL MODEL RESULTS ===")
        print(f"Training R² Score: {train_score:.4f}")
        print(f"Test R² Score: {test_score:.4f}")
        
        # Get feature information
        poly = pipeline.named_steps['poly']
        print(f"Number of polynomial features created: {poly.n_output_features_}")
        
        self.polynomial_pipeline = pipeline
        self.results = {
            'X_train': X_train, 'X_test': X_test,
            'y_train': y_train, 'y_test': y_test,
            'y_train_pred': y_train_pred, 'y_test_pred': y_test_pred,
            'train_score': train_score, 'test_score': test_score,
            'model_type': 'Polynomial'
        }
        
        return self.results
    
    def train_manual_polynomial_model(self, test_size=0.2, random_state=42, max_poly_features=3):
        """Train with manual polynomial features for better control"""
        print("Training with Manual Polynomial Features...")
        
        # Select only a few features for polynomial expansion to avoid memory issues
        selected_features = self.numeric_features[:max_poly_features]
        remaining_features = [f for f in self.numeric_features if f not in selected_features]
        
        print(f"Creating polynomial features for: {selected_features}")
        print(f"Keeping original features for: {remaining_features}")
        
        # Create manual polynomial features
        X_manual = self.X.copy()
        
        # Add polynomial terms for selected features
        for feature in selected_features:
            for d in range(2, self.degree + 1):
                X_manual[f'{feature}_pow_{d}'] = X_manual[feature] ** d
        
        # Add interaction terms between selected features
        for i, feat1 in enumerate(selected_features):
            for feat2 in selected_features[i+1:]:
                X_manual[f'{feat1}_{feat2}_interaction'] = X_manual[feat1] * X_manual[feat2]
        
        print(f"Original features: {self.X.shape[1]}")
        print(f"Manual polynomial features: {X_manual.shape[1]}")
        print(f"Total features after expansion: {X_manual.shape[1]}")
        
        # Build simple pipeline for manual features
        if self.model_type.lower() == 'lasso':
            model = Lasso(alpha=self.alpha, max_iter=10000, random_state=42)
        else:
            model = Ridge(alpha=self.alpha, max_iter=10000, random_state=42)
        
        manual_pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('model', model)
        ])
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X_manual, self.y, test_size=test_size, random_state=random_state
        )
        
        manual_pipeline.fit(X_train, y_train)
        self.is_fitted = True
        
        # Make predictions
        y_train_pred = manual_pipeline.predict(X_train)
        y_test_pred = manual_pipeline.predict(X_test)
        
        # Calculate scores
        train_score = r2_score(y_train, y_train_pred)
        test_score = r2_score(y_test, y_test_pred)
        
        print("\n=== MANUAL POLYNOMIAL MODEL RESULTS ===")
        print(f"Training R² Score: {train_score:.4f}")
        print(f"Test R² Score: {test_score:.4f}")
        print(f"Total features used: {X_manual.shape[1]}")
        
        self.manual_pipeline = manual_pipeline
        self.X_manual = X_manual
        self.results = {
            'X_train': X_train, 'X_test': X_test,
            'y_train': y_train, 'y_test': y_test,
            'y_train_pred': y_train_pred, 'y_test_pred': y_test_pred,
            'train_score': train_score, 'test_score': test_score,
            'model_type': 'Manual Polynomial'
        }
        
        return self.results
    
    def plot_results(self, max_features=5):
        """Plot actual vs predicted values for numeric features"""
        if not self.is_fitted:
            print("Model not trained yet. Call train() first.")
            return
        
        X_test = self.results['X_test'] if 'X_test' in self.results else self.results['X_test']
        y_test = self.results['y_test']
        y_test_pred = self.results['y_test_pred']
        
        # For manual polynomial, we need to use original features for plotting
        if hasattr(self, 'X_manual'):
            # Use original numeric features for plotting
            original_features = self.numeric_features[:min(max_features, len(self.numeric_features))]
            X_test_original = self.X.loc[X_test.index] if hasattr(X_test, 'index') else self.X.iloc[X_test.index]
        else:
            original_features = self.numeric_features[:min(max_features, len(self.numeric_features))]
            X_test_original = X_test[original_features]
        
        for i, feature in enumerate(original_features):
            plt.figure(figsize=(10, 6))
            plt.scatter(X_test_original[feature], y_test, alpha=0.5, label='Actual', color='blue')
            plt.scatter(X_test_original[feature], y_test_pred, alpha=0.5, label='Predicted', color='red')
            plt.xlabel(feature)
            plt.ylabel('CO2 Emissions (g/km)')
            plt.title(f'{feature} vs CO2 Emissions (Test Set)\n{self.results.get("model_type", "Model")}')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.show()
    
    def plot_residuals(self):
        """Plot residuals to check model performance"""
        if not self.is_fitted:
            print("Model not trained yet. Call train() first.")
            return
        
        y_test = self.results['y_test']
        y_test_pred = self.results['y_test_pred']
        residuals = y_test - y_test_pred
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Residuals vs Predicted
        ax1.scatter(y_test_pred, residuals, alpha=0.5)
        ax1.axhline(y=0, color='red', linestyle='--')
        ax1.set_xlabel('Predicted Values')
        ax1.set_ylabel('Residuals')
        ax1.set_title('Residuals vs Predicted Values')
        ax1.grid(True, alpha=0.3)
        
        # Distribution of residuals
        ax2.hist(residuals, bins=30, alpha=0.7, edgecolor='black')
        ax2.set_xlabel('Residuals')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Distribution of Residuals')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def compare_models(self):
        """Compare different modeling approaches"""
        print("\n" + "="*50)
        print("MODEL COMPARISON")
        print("="*50)
        
        results = {}
        
        # Train all models
        print("\n1. Training Simple Linear Model...")
        results['simple'] = self.train_simple_model()
        
        print("\n2. Training Polynomial Model...")
        try:
            results['poly'] = self.train_polynomial_model()
        except Exception as e:
            print(f"Polynomial model failed: {e}")
            print("Skipping polynomial model due to memory issues...")
            results['poly'] = {'test_score': -1, 'model_type': 'Polynomial (Failed)'}
        
        print("\n3. Training Manual Polynomial Model...")
        results['manual'] = self.train_manual_polynomial_model()
        
        # Create comparison table
        comparison_data = []
        for key, result in results.items():
            if 'test_score' in result and result['test_score'] != -1:
                comparison_data.append({
                    'Model': result.get('model_type', key),
                    'Train_R2': f"{result['train_score']:.4f}",
                    'Test_R2': f"{result['test_score']:.4f}"
                })
        
        comparison = pd.DataFrame(comparison_data)
        
        print("\n" + comparison.to_string(index=False))
        
        # Find best model
        if not comparison.empty:
            best_test_r2 = comparison['Test_R2'].astype(float).max()
            best_model = comparison[comparison['Test_R2'].astype(float) == best_test_r2].iloc[0]
            
            print(f"\n🏆 Best Model: {best_model['Model']} (Test R²: {best_model['Test_R2']})")
        
        return comparison

def main():
    """Main function to run the CO2 emission prediction"""
    print("CO2 Emission Prediction using scikit-learn")
    print("Using ONLY numeric features (no categorical data transformation)")
    print("=" * 60)
    
    # Initialize the predictor
    predictor = CO2EmissionPredictor(
        degree=2, 
        alpha=1.0, 
        model_type='ridge',
        interaction_only=True
    )
    
    try:
        # Load data
        predictor.load_data('../data/CO2 Emissions_Canada.csv')
        
        # Explore data
        predictor.explore_data()
        
        # Prepare features (only numeric)
        predictor.prepare_features()
        
        print("\n" + "="*60)
        print("TRAINING MODELS (NUMERIC FEATURES ONLY)")
        print("="*60)
        
        # Compare all models
        comparison = predictor.compare_models()
        
        # Generate visualizations using the best model
        print("\n" + "="*60)
        print("GENERATING VISUALIZATIONS")
        print("="*60)
        
        predictor.plot_results(max_features=3)
        predictor.plot_residuals()
        
    except Exception as e:
        print(f"Error occurred: {e}")
        print("Trying with simplest model only...")
        results_simple = predictor.train_simple_model()
        predictor.plot_results(max_features=3)

if __name__ == "__main__":
    main()