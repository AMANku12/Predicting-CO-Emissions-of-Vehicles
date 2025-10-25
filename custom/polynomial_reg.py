import numpy as np
import matplotlib.pyplot as plt

class GeneratePolynomialFeatures:
    def __init__(self):
        pass

    def generate_polynomial_features(self, X_num: np.ndarray, degree: int=2) -> np.ndarray:
        samples, features = X_num.shape
        # add bias term
        poly_features = [np.ones((samples, 1))]  # bias term
        # add original features and their powers
        for i in range(features):
            for d in range(1, degree+1):
                poly_features.append(X_num[:, i]**d)
        # add interaction terms
        for i in range(features):
            for j in range(i+1, features):
                poly_features.append(X_num[:, i]*X_num[:, j])
            
        return np.column_stack(poly_features)

class PolynomialRegression:
    def __init__(self, learning_rate: float=0.01, iterations:int=1000, lembda_reg: float=0.0, reg_type: str='L2', eita: float=0.001):
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.lembda_reg = lembda_reg
        self.reg_type = reg_type
        self.eita = eita
        self.w = None
        self.b = None
        self.cost_history = []
        return
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        features = X.shape[1]
        self.w = np.zeros((features, 1))
        for i in range(self.iterations):
            grad = self.compute_gradient(X, y, self.w)
            self.w -= self.learning_rate * grad
            cost  = self.compute_cost(X, y, self.w)
            self.cost_history.append(cost)
            if i > 0 and abs(self.cost_history[i-1] - cost) < self.eita:
                break
            # if i % 100 == 0:
            #     print(f"Iteration {i}, Cost: {cost}")
        return
    
    def compute_gradient(self, X: np.ndarray, y: np.ndarray, w: np.ndarray)->np.ndarray:
        samples = X.shape[0]
        y_pred = X @ w
        error = y_pred - y
        grad = (1/samples) * (X.T @ error)

        if self.reg_type == 'L2':
            grad[1:] += (self.lembda_reg / samples) * w[1:]
        elif self.reg_type == 'L1':
            grad[1:] += (self.lembda_reg / samples) * np.sign(w[1:])
        return grad
    
    def compute_cost(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
        samples = X.shape[0]
        y_pred = X @ w
        mse = (1/(2*samples)) * np.sum((y_pred - y)**2)
        if self.reg_type == 'L2':
            reg_term = (self.lembda_reg / (2*samples)) * np.sum(w[1:]**2)
            mse += reg_term
        elif self.reg_type == 'L1':
            reg_term = (self.lembda_reg / (2*samples)) * np.sum(np.abs(w[1:]))
            mse += reg_term
        return mse
    
    def get_weights(self) -> np.ndarray:
        if self.w is None:
            raise ValueError("Model is not trained yet. Call 'fit' before getting weights.")
        return self.w

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.w is None:
            raise ValueError("Model is not trained yet. Call 'fit' before 'predict'.")
        y_pred = X @ self.w
        return y_pred
    
    def r2_score(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        ss_total = np.sum((y_true - np.mean(y_true)) ** 2)
        ss_residual = np.sum((y_true - y_pred) ** 2)
        r2 = 1 - (ss_residual / ss_total)
        return r2
    
    def plot_cost(self) -> None:
        plt.plot(range(len(self.cost_history)), self.cost_history)
        plt.xlabel('Iterations')
        plt.ylabel('Cost')
        plt.title('Cost Function Convergence')
        plt.show()
        return


if __name__ == "__main__":
    pass
