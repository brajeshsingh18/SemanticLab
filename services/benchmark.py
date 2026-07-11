from pathlib import Path
import pandas as pd
import json

def load_benchmark():

    rows=[]

    for file in Path("saved_models").rglob("*metrics.json"):

        with open(file,"r",encoding="utf-8") as f:
            metrics=json.load(f)

        parts=file.parts

        category=""
        embedding=""
        handcrafted=False
        similarity=False
        cross_encoder=False
        model=file.stem.replace("_metrics","")

        if parts[1] in ["bow","tfidf","word2vec","fasttext"]:

            category="ML"
            embedding=parts[1]

            if "with_features" in parts:
                handcrafted=True

        elif parts[1]=="sentence_transformer":

            category="ML"
            embedding="sentence_transformer"

            if "with_features" in parts:
                handcrafted=True

            if "with_similarity_features" in parts:
                similarity=True

        elif parts[1]=="deep_learning":

            category="Deep Learning"
            embedding="-"
            handcrafted="-"
            similarity="-"
            model=parts[2]

        elif parts[1]=="transformers":

            category="Transformer"
            embedding="cross_encoder"
            handcrafted="-"
            similarity="-"
            cross_encoder=True
            model="cross_encoder"

        elif parts[1]=="hybrid":

            category="Hybrid"
            embedding="sentence_transformer"
            handcrafted=True
            similarity=True
            cross_encoder=True
            model="random_forest"

        rows.append({

            "category":category,
            "embedding":embedding,
            "handcrafted_features":handcrafted,
            "similarity_features":similarity,
            "cross_encoder":cross_encoder,
            "model":model,
            **metrics

        })

    df=pd.DataFrame(rows)

    columns=[
        "category",
        "embedding",
        "handcrafted_features",
        "similarity_features",
        "cross_encoder",
        "model",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "training_time_seconds"
    ]

    for col in columns:
        if col not in df.columns:
            df[col]=None

    df=df[columns]
    pipeline=[]

    for _,row in df.iterrows():
        if row["category"]=="Transformer":
            pipeline.append("Cross Encoder")

        elif row["category"]=="Hybrid":
            pipeline.append("Sentence Transformer + Handcrafted + Similarity + Cross Encoder")
        
        else:
            p=[]
            if row["embedding"]!="-":
                p.append(row["embedding"].replace("_"," ").title())
            if row["handcrafted_features"]==True:
                p.append("Handcrafted")
            if row["similarity_features"]==True:
                p.append("Similarity")
            if row["cross_encoder"]==True:
                p.append("Cross Encoder")
            pipeline.append(" + ".join(p))

    df["pipeline"]=pipeline
    df=df.sort_values("accuracy",ascending=False).reset_index(drop=True)
    return df


if __name__=="__main__":

    df=load_benchmark()
    print(df)
    df.to_csv("saved_models/benchmark/benchmark.csv",index=False)