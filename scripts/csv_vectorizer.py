

from langchain.text_splitter import RecursiveCharacterTextSplitter
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams
from qdrant_client.models import PointStruct, VectorParams
import pandas as pd
from tqdm import tqdm
import requests
import json

import os

openai_client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY")
EMBED_MODEL = "nomic-embed-text"
COLLECTION = "csv_data"


# 1️⃣ Create both clients separately
qdrant_client = QdrantClient(path="../vector_db/qdrant_data")  # or "http://localhost:6333" for a running server

def embed_text(text):
    res = requests.post(
        "http://localhost:11434/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text}
    )
    return res.json()["embedding"]

df = pd.read_csv("../data/csv/data.csv")

def format_row(row):
    #Index,Customer Id,First Name,Last Name,Company,City,Country,Phone 1,Phone 2,Email,Subscription Date,Website
    return (
        f"ID: {row['Index']}. "
        f"First Name: {row['First Name']}. "
        f"Last Name: {row['Last Name']}. "
        f"Country: {row['Country']}. "
        f"Subscription Date: {row['Subscription Date']}"
    )

def save():
    
    texts = df.apply(format_row, axis=1).tolist()
    example_vec = embed_text("test sentence")

    qdrant_client.recreate_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=len(example_vec), distance="Cosine")
    )

    
    points = []
    for i, text in enumerate(tqdm(texts, desc="Indexing CSV")):
        vector = embed_text(text)
        points.append(PointStruct(
            id=int(df.iloc[i]["Index"]),
            vector=vector,
            payload=df.iloc[i].to_dict()
        ))

    qdrant_client.upsert(collection_name=COLLECTION, points=points)
    print("✅ CSV indexed successfully with nomic-embed-text!")

def search_csv(query, top_k=50):
    # Generate embedding locally
    res = requests.post(
        "http://localhost:11434/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": query}
    )
    query_vec = res.json()["embedding"]

    # Query Qdrant
    results = qdrant_client.query_points(
        collection_name=COLLECTION,
        query=query_vec,
        limit=top_k,
        with_payload=True
    )

    context = ""

    for hit in results.points:
        context += json.dumps(hit.payload) +"\n"
        print("→", hit.payload)

    return context

def gpt5inaction():
    # 1. Get context from your vector DB
    context = search_csv("subscribed at September 2020")

    question = "how many customer subscribed at September 2020"
    # 2. Build a prompt that combines both
    prompt = f"Use the following context to answer accurately:\n\n{context}\n\nQuestion: {question}"

    # 3. Ask GPT-5
    completion = openai_client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {"role": "system", "content": "You are an expert assistant that answers based on the provided context."},
            {"role": "user", "content": prompt}
        ]
    )

    print(completion.choices[0].message.content)




if __name__ == "__main__":
    #save()
    gpt5inaction()
