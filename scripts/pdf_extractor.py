

import pdfplumber
from langchain.text_splitter import RecursiveCharacterTextSplitter
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams
import os

openai_client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY")

# 1️⃣ Create both clients separately
qdrant_client = QdrantClient(path="../vector_db/qdrant_data")  # or "http://localhost:6333" for a running server

def save():
    # 2️⃣ Extract text from PDF
    text = ""
    with pdfplumber.open("../data/pdfs/document.pdf") as pd:
        for page in pd.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
   


    # 3️⃣ Split text into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_text(text)

    # 4️⃣ Generate embeddings with OpenAI

    embeddings = []
    total = len(chunks)
    count = 0
    for chunk in chunks:
        print(f"{count}/{total}".format(count, total))
        embeddings.append(openai_client.embeddings.create(
            model="text-embedding-3-small",
            input=chunk
        ).data[0].embedding)
        count +=1

    # 5️⃣ Create a Qdrant collection (only once)
    qdrant_client.recreate_collection(
        collection_name="data_csv",
        vectors_config=VectorParams(size=len(embeddings[0]), distance="Cosine"),
    )

    # 6️⃣ Upload points to Qdrant
    points = [
        PointStruct(
            id=i,
            vector=embeddings[i],
            payload={"text": chunks[i], "source": "data.csv"}
        )
        for i in range(len(embeddings))
    ]

    qdrant_client.upsert(collection_name="data_csv", points=points)
    print("✅ PDF indexed successfully!")


def test():
    # 7️⃣ Run a semantic search
    query = "2021"
    query_vector = openai_client.embeddings.create(
        model="text-embedding-3-small",
        input=query
    ).data[0].embedding

    results = qdrant_client.query_points(
        collection_name="data_csv",
        query=query_vector,
        limit=5
    )
    context = ""

    for hit in results.points:
        context += hit.payload["text"]
        print("→", hit.payload["text"])
    return context

def gpt5inaction():
    # 1. Get context from your vector DB
    context = test()

    question = "how many customers have be subscribed at 2021"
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
