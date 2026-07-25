import os
import faiss # type: ignore
import numpy as np
import pandas as pd
from google import genai
# from openai import OpenAI
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer # type: ignore

embedding_model = None
index = None
documents = None
gemini_model = None

def initialize_rag():
    global embedding_model
    global index
    global documents
    global gemini_model

    print("Loading dataset...")

    df = load_dataset()

    print("Creating documents...")

    documents = create_documents(df)

    print("Building embeddings...")

    embedding_model, index = build_faiss_index(documents)

    print("Loading Gemini...")

    gemini_model = configure_gemini()
    # gemini_model = configure_openrouter()


    print("RAG Ready!")

def load_dataset():
    """Load the retail dataset and create the Revenue column."""

    df = pd.read_excel("Dataset/Online Retail.xlsx")
    df["Revenue"] = df["Quantity"] * df["UnitPrice"]

    return df


def create_documents(df):
    """Convert dataset rows into text documents."""

    documents = []

    for _, row in df.head(500).iterrows():

        # text = (
        #     "Customer from {} bought {} units of {} and generated revenue of £{}"
        # ).format(
        #     row["Country"],
        #     row["Quantity"],
        #     row["Description"],
        #     round(row["Revenue"], 2)
        # )

    
        text = f"""
            Invoice: {row["InvoiceNo"]}
            Country: {row["Country"]}
            Customer ID: {row["CustomerID"]}
            Product: {row["Description"]}
            Quantity: {row["Quantity"]}
            Unit Price: £{row["UnitPrice"]}
            Revenue: £{round(row["Revenue"],2)}
            """
        documents.append(text)
        # print(documents)

    return documents


def build_faiss_index(documents):
    """Generate embeddings and create FAISS index."""

    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

    embeddings = embedding_model.encode(
        documents,
        show_progress_bar=True
    )

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(np.array(embeddings))

    return embedding_model, index


def search_documents(query, embedding_model, index, documents):
    """Search the most relevant documents."""

    query_vector = embedding_model.encode([query])

    distance, ids = index.search(query_vector, 3)

    retrieved_documents = []

    for i in ids[0]:
        retrieved_documents.append(documents[i])
    
    print(f"retrived documents:- {retrieved_documents}")
    return " ".join(retrieved_documents)

# using client genai-----------------------------
def configure_gemini():
    """Load Gemini API."""

    load_dotenv()

    api_key = os.getenv("GOOGLE_API_KEY")

    client = genai.Client(api_key=api_key)
    print(client)

    return client

# generate answer using gemini api key---------------------------
def generate_answer(query, context, client):
    """Generate answer using Gemini."""
    prompt = f"""
You are a Senior Retail Business Analyst.

Your job is to analyze retail transaction data and provide clear,
professional business insights.

Instructions:

Rules:
- Return plain text only.
- Do NOT use Markdown.
- Do NOT use ** or * characters.
- Do NOT use headings with Markdown.
- Use simple numbered points or bullet points using "-".
- Write natural English.
- Use actual line breaks.
- Do not mention "Based on the provided context."

Context:
{context}

Question:
{query}
"""

    response = client.models.generate_content(
        model = "gemini-3.5-flash",
        # model = "gemini-2.5-flash-lite",
        contents = prompt
        )

    return response.text

# using openai router model-------------------------
# def configure_openrouter():
#     load_dotenv()

#     api_key = os.getenv("OPENAI_API_ROUTER")

#     client = OpenAI(
#         api_key=api_key,
#         base_url="https://openrouter.ai/api/v1"
#     )

#     return client

# generate openai router api key-------------------------------
# def generate_answer(query, context, client):
#     prompt = f"""
# You are an expert Retail Business Analyst.

# Answer ONLY using the provided context.

# Rules:
# - Do not copy the context.
# - Summarize the important insights.
# - Write in proper English.
# - Use bullet points.
# - Do not print Markdown tables.
# - If information is missing, clearly say so.
# - Keep the answer under 200 words.

# Context:
# {context}

# Question:
# {query}
# """

#     response = client.chat.completions.create(
#         model="openai/gpt-oss-20b:free",
#         messages=[
#             {
#                 "role": "user",
#                 "content": prompt
#             }
#         ]
#     )
#     print(response)

#     return response.choices[0].message.content

# ask questions------------------------------
def ask_question(query):
    """Main function for FastAPI."""
    context = search_documents(
        query,
        embedding_model,
        index,
        documents
    )

    answer = generate_answer(
        query,
        context,
        gemini_model
    )

    return answer

# main funtion to load dataset and other stuff.
def main():

    print("\nLoading Dataset...\n")

    df = load_dataset()

    print("Creating Documents...\n")

    documents = create_documents(df)

    print("Building Embeddings...\n")

    embedding_model, index = build_faiss_index(documents)

    gemini_model = configure_gemini()
    # openai_model = configure_openrouter()

    while True:

        print("\n--------------------------------------")

        query = input("Ask your question (type exit to quit): ")

        if query.lower() == "exit":
            print("\nProgram Closed.")
            break

        context = search_documents(
            query,
            embedding_model,
            index,
            documents
        )

        print("\nRetrieved Context:\n")
        print(context)

        answer = generate_answer(
            query,
            context,
            gemini_model
        )

        print("\nAI Answer:")
        print(answer)


if __name__ == "__main__" :
    main()

