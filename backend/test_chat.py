import os
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
genai.configure(api_key=GEMINI_API_KEY)

try:
    gemini_model = genai.GenerativeModel(
        model_name="gemini-flash-latest",
        system_instruction="You are an AI"
    )
    chat = gemini_model.start_chat(history=[])
    res = chat.send_message("Hello")
    print("SUCCESS")
except Exception as e:
    print(f"ERROR: {e}")
