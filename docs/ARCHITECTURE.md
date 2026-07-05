# System Architecture

## Overview

SemanticLab follows a modular architecture where each stage of the semantic similarity pipeline is implemented as an independent component. This allows different preprocessing techniques, embedding methods, feature engineering strategies, and prediction models to be combined without affecting the rest of the system.

---

## High-Level Architecture

```text
                User

                  │
                  ▼

        Streamlit Web Interface

                  │
                  ▼

         Pipeline Controller

                  │
      ┌───────────┼───────────┐
      ▼           ▼           ▼

 Preprocessing  Embeddings  Features

      └───────────┼───────────┘
                  ▼

          Prediction Model

                  │
                  ▼

      Results & Analytics
```

---

## Components

### 1. User Interface

Provides an interactive Streamlit interface where users can:

- Enter question pairs
- Select embeddings
- Select prediction models
- Configure pipeline settings
- View predictions and analytics

---

### 2. Preprocessing

Responsible for cleaning and normalizing text.

Examples:

- Lowercasing
- HTML removal
- URL removal
- Contraction expansion
- Lemmatization

---

### 3. Embedding Layer

Converts text into numerical representations.

Supported / Planned:

- Bag of Words
- TF-IDF
- Word2Vec
- Sentence Transformers

---

### 4. Feature Engineering

Generates handcrafted features such as:

- Common words
- Token similarity
- Length features
- Fuzzy matching scores

---

### 5. Prediction Layer

Processes feature vectors using machine learning or deep learning models.

Current:

- Random Forest

Future:

- Logistic Regression
- XGBoost
- BiLSTM
- Transformer-based models

---

### 6. Analytics

Displays:

- Prediction
- Confidence score
- Similarity score
- Model comparison
- Performance metrics

---

## Data Flow

```text
Question Pair
      │
      ▼
Preprocessing
      │
      ▼
Embedding
      │
      ▼
Feature Engineering
      │
      ▼
Prediction Model
      │
      ▼
Results & Analytics
```

---

## Design Principles

- **Modular:** Each component works independently.
- **Reusable:** Common functions are shared across models.
- **Extensible:** New embeddings and models can be added easily.
- **Scalable:** The architecture supports future enhancements without major redesign.

---

## Summary

SemanticLab separates preprocessing, embeddings, feature engineering, prediction, and visualization into independent modules. This modular design makes the platform easy to extend while allowing users to experiment with different NLP pipelines through a unified interface.