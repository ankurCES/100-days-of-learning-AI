# Day 1: The Perceptron

Today marks the beginning of the #100DaysOfAI challenge. The focus for this initial phase is on the foundational concepts that underpin modern artificial intelligence.

We start with the most fundamental building block of a neural network: the **Perceptron**.

## What is a Perceptron?

A Perceptron is a simple algorithm for supervised learning of binary classifiers. It's a type of linear classifier, i.e., a classification algorithm that makes its predictions based on a linear predictor function combining a set of weights with the feature vector.

The core components are:
1.  **Inputs (x_i):** A vector of numerical features.
2.  **Weights (w_i):** Each input has a corresponding weight, representing its importance. These are adjusted during training.
3.  **Bias (b):** A value that allows shifting the activation function threshold.
4.  **Weighted Sum:** The inputs are multiplied by their weights, summed up, and the bias is added (`z = Σ(x_i * w_i) + b`).
5.  **Activation Function:** The weighted sum is passed through a step function. If the result is above a threshold (often 0), it outputs 1; otherwise, it outputs 0.

The learning process involves iterating through a labeled dataset and adjusting the weights and bias whenever the Perceptron makes an incorrect prediction. This is done using the Perceptron learning rule:

`weight_new = weight_old + learning_rate * (expected_output - predicted_output) * input`

This simple mechanism allows the Perceptron to learn to separate linearly separable data. While limited on its own, it is the conceptual precursor to more complex neurons and multi-layer networks (MLPs) that can solve non-linear problems.
