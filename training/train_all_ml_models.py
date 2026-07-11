from training.train_ml_models import train_pipeline

EMBEDDINGS = ["bow","tfidf","word2vec","fasttext","sentence_transformer"]

for embedding in EMBEDDINGS:
    print(f"\nTraining {embedding}")
    train_pipeline(embedding_name=embedding,use_classical_features=False,use_similarity_features=False)
    train_pipeline(embedding_name=embedding,use_classical_features=True,use_similarity_features=False)

    if embedding == "sentence_transformer":
        train_pipeline(embedding_name=embedding,use_classical_features=False,use_similarity_features=True)
        train_pipeline(embedding_name=embedding,use_classical_features=True,use_similarity_features=True)