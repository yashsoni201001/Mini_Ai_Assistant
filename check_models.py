import os
from dotenv import load_dotenv
# import google.generativeai as genai # type: ignore
from google import genai

load_dotenv()

# genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# for model in genai.list_models():
#     if "generateContent" in model.supported_generation_methods:
#         print(model.name)

client = genai.Client(
    api_key=os.getenv("GOOGLE_API_KEY")
)

models = client.models.list()

for model in models:
    print(model.name)