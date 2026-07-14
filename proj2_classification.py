"""
Project 2: Data Classification Using AI
-----------------------------------------
Goal: build a basic classification model on a small dataset.

Dataset: the classic Iris flower dataset (150 samples, 4 numeric features,
3 species). It's small, clean, and ships directly with scikit-learn, so
there's no separate download step -- good for keeping the focus on the
actual ML workflow: load -> split -> train -> evaluate.

Model: K-Nearest Neighbors. It's easy to reason about (it just looks at
the closest labeled points and votes) which makes it a good "simple
classification algorithm" for a first project, compared to something
like a neural net where the internals are harder to inspect.

Run it with: python proj2_classification.py
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def load_and_explore():
    """Step 1: load the dataset and print a quick sanity-check summary."""
    data = load_iris()
    X, y = data.data, data.target
    feature_names = data.feature_names
    target_names = data.target_names

    print("=== Dataset overview ===")
    print(f"Samples: {X.shape[0]}, Features: {X.shape[1]}")
    print(f"Feature names: {feature_names}")
    print(f"Classes: {list(target_names)}")

    # Quick class balance check -- worth knowing before you trust accuracy
    # as a metric. A wildly imbalanced dataset would need a different
    # evaluation approach (e.g. F1 instead of raw accuracy).
    unique, counts = np.unique(y, return_counts=True)
    print("Class balance:", dict(zip([target_names[i] for i in unique], counts)))
    print()

    return X, y, feature_names, target_names


def split_data(X, y, test_size=0.2, seed=42):
    """
    Step 2: split into training and testing sets.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    print(f"Training samples: {len(X_train)} | Testing samples: {len(X_test)}")
    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train, n_neighbors=5):
    """
    Step 3: apply a simple classification algorithm.

    Features are scaled first because KNN relies on distance calculations --
    if one feature happened to be measured on a much bigger scale than
    another, it would unfairly dominate the "closeness" calculation.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = KNeighborsClassifier(n_neighbors=n_neighbors)
    model.fit(X_train_scaled, y_train)

    return model, scaler


def evaluate_model(model, scaler, X_test, y_test, target_names):
    """Step 4: see how the trained model does on data it has never seen."""
    X_test_scaled = scaler.transform(X_test)
    predictions = model.predict(X_test_scaled)

    acc = accuracy_score(y_test, predictions)
    print(f"\n=== Results ===")
    print(f"Accuracy: {acc:.2%}")

    print("\nClassification report:")
    print(classification_report(y_test, predictions, target_names=target_names))

    print("Confusion matrix (rows = actual, columns = predicted):")
    print(confusion_matrix(y_test, predictions))

    return predictions


def try_a_few_neighbor_values(X_train, y_train, X_test, y_test):
    """
    Bonus: since 'n_neighbors' is a somewhat arbitrary choice, it's worth
    showing that the result isn't a fluke of picking one lucky number.
    This loop just sanity-checks a small range of k values.
    """
    print("\n=== Checking a few values of k (n_neighbors) ===")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    for k in (1, 3, 5, 7, 9):
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train_scaled, y_train)
        acc = model.score(X_test_scaled, y_test)
        print(f"k={k}: accuracy = {acc:.2%}")


def classify_new_sample(model, scaler, target_names):
    """
    Demo: run one made-up flower measurement through the trained model,
    just to show the model being used for something concrete rather than
    just producing a metric on a test set.
    """
    sample = np.array([[5.9, 3.0, 4.2, 1.5]])  # sepal/petal length & width
    sample_scaled = scaler.transform(sample)
    prediction = model.predict(sample_scaled)[0]
    probabilities = model.predict_proba(sample_scaled)[0]

    print("\n=== Classifying a new, unseen sample ===")
    print(f"Input measurements: {sample.tolist()[0]}")
    print(f"Predicted species: {target_names[prediction]}")
    for name, prob in zip(target_names, probabilities):
        print(f"  P({name}) = {prob:.2f}")


if __name__ == "__main__":
    X, y, feature_names, target_names = load_and_explore()
    X_train, X_test, y_train, y_test = split_data(X, y)
    model, scaler = train_model(X_train, y_train)
    evaluate_model(model, scaler, X_test, y_test, target_names)
    try_a_few_neighbor_values(X_train, y_train, X_test, y_test)
    classify_new_sample(model, scaler, target_names)
