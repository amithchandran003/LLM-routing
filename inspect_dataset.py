
import json
import re
from collections import Counter, defaultdict

from src.data_loader import load_jsonl

queries, labels = load_jsonl("data/data.jsonl")

print("\n========== DATASET OVERVIEW ==========")
print("Total records:", len(queries))
print("Unique labels:", len(set(labels)))

# Class distribution
distribution = Counter(labels)

print("\n========== CLASS DISTRIBUTION ==========")
for label, count in distribution.most_common():
    print(f"{label:35} {count:4}")

# Inspect representative examples
examples = defaultdict(list)

for query, label in zip(queries, labels):
    if len(examples[label]) < 3:
        examples[label].append(query)

print("\n========== SAMPLE QUERIES BY LABEL ==========")

for label, samples in examples.items():
    print(f"\nMODEL: {label}")
    for i, query in enumerate(samples, 1):
        print(f"{i}. {query}")

# Exact duplicate detection
normalized = [
    re.sub(r"\s+", " ", q.strip().lower())
    for q in queries
]

print("\n========== DUPLICATE ANALYSIS ==========")
print("Unique normalized queries:", len(set(normalized)))
print("Duplicate records:", len(normalized) - len(set(normalized)))

# Query length statistics
lengths = [len(q.split()) for q in queries]

print("\n========== QUERY LENGTH ==========")
print("Average words:", sum(lengths) / len(lengths))
print("Shortest query:", min(lengths))
print("Longest query:", max(lengths))
