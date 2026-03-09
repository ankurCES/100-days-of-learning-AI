import numpy as np

class Perceptron:
    """
    A simple implementation of the Perceptron algorithm.
    """
    def __init__(self, learning_rate=0.01, epochs=100):
        """
        Initializes the Perceptron.

        Args:
            learning_rate (float): The step size for weight updates.
            epochs (int): The number of passes over the training dataset.
        """
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = None

    def _step_function(self, x):
        """
        The activation function (Heaviside step function).
        """
        return np.where(x >= 0, 1, 0)

    def fit(self, X, y):
        """
        Trains the Perceptron on the given dataset.

        Args:
            X (np.array): Training vectors, where n_samples is the number of samples and
                          n_features is the number of features.
            y (np.array): Target values.
        """
        n_samples, n_features = X.shape
        
        # Initialize weights and bias to zeros
        self.weights = np.zeros(n_features)
        self.bias = 0

        # Perceptron learning rule
        for _ in range(self.epochs):
            for idx, x_i in enumerate(X):
                linear_output = np.dot(x_i, self.weights) + self.bias
                y_predicted = self._step_function(linear_output)

                # Update weights and bias if the prediction is incorrect
                update = self.learning_rate * (y[idx] - y_predicted)
                self.weights += update * x_i
                self.bias += update

    def predict(self, X):
        """
        Predicts the class label for the given data.

        Args:
            X (np.array): Input data.

        Returns:
            np.array: Predicted class labels.
        """
        linear_output = np.dot(X, self.weights) + self.bias
        return self._step_function(linear_output)

# --- Example Usage: Learning the AND Gate ---
if __name__ == "__main__":
    print("Training a Perceptron to learn the AND gate logic.")
    
    # Prepare the dataset for an AND gate
    # Inputs: [0,0], [0,1], [1,0], [1,1]
    # Outputs: 0, 0, 0, 1
    X_train = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y_train = np.array([0, 0, 0, 1])

    # Create and train the perceptron
    perceptron = Perceptron(learning_rate=0.1, epochs=10)
    perceptron.fit(X_train, y_train)

    print("\\nTrained Weights:", perceptron.weights)
    print("Trained Bias:", perceptron.bias)

    # Test the perceptron's predictions
    print("\\n--- Predictions ---")
    for x_i, true_label in zip(X_train, y_train):
        prediction = perceptron.predict(x_i)
        print(f"Input: {x_i}, True: {true_label}, Predicted: {prediction}")

    # Test with a new input
    test_input = np.array([1, 0])
    prediction = perceptron.predict(test_input)
    print(f"\\nTest Input: {test_input}, Predicted: {prediction}")
