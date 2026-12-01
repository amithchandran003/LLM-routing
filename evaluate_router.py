from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from src.data_loader import load_jsonl
from src.embedder import Embedder
from src.classifier import Router

# Load dataset
queries, labels = load_jsonl("data/data.jsonl")

# Generate embeddings
embedder = Embedder()
X = embedder.encode(queries, show_progress=True)

# Reproduce original split
X_train, X_test, y_train, y_test = train_test_split(
    X, labels, test_size=0.2, random_state=42
)

# Load trained classifier
router = Router(embedder=embedder)

if not router.is_trained():
    raise RuntimeError("Trained router not found")

# Predict
predictions = router.clf.predict(X_test)

# Metrics
print("\n========== ROUTER EVALUATION ==========")
print("Test samples:", len(y_test))
print("Accuracy:", accuracy_score(y_test, predictions))
print("Macro F1 and weighted F1:")

print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

print("\n========== LABEL DISTRIBUTION ==========")
print("Training:", Counter(y_train))
print("Testing:", Counter(y_test))

# Find most frequent classification errors
cm = confusion_matrix(y_test, predictions, labels=router.clf.classes_)

errors = []
for i, actual in enumerate(router.clf.classes_):
    for j, predicted in enumerate(router.clf.classes_):
        if i != j and cm[i, j] > 0:
            errors.append((cm[i, j], actual, predicted))

print("\n========== TOP CONFUSIONS ==========")
for count, actual, predicted in sorted(errors, reverse=True)[:10]:
    print(f"{actual} predicted as {predicted}: {count}")
