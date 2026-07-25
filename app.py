from fastapi import FastAPI
from rag import ask_question, initialize_rag
from analytics import get_top_country, get_top_products, get_total_revenue

app = FastAPI()

@app.on_event("startup")
def startup():
    initialize_rag()

@app.get("/")
def home():
    return {"message": "Running"}

@app.get("/health")
def health():

    return {
        "status": "success",
        "message": "Mini AI Assistant API is healthy"
    }

@app.get("/ask")
def ask(query: str):

    try:

        answer = ask_question(query)
        print("----------------------")
        print(answer)
        print("----------------------")

        return {
            "status": "success",
            "question": query,
            "answer": answer
        }

    except Exception as e:

        return {
            "status": "error",
            "message": str(e)
        }
    
@app.get("/analytics")
def analytics():

    return {
        "total_revenue": get_total_revenue(),
        "top_products": get_top_products().to_dict(),
        "top_country": get_top_country().to_dict()
    }