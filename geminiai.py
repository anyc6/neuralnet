from importlib.resources import contents
from google import genai

# The client gets the API key from the environment variable `GEMINI_API_KEY`.
client = genai.Client()

models = ["gemini-2.5-flash-lite","gemini-3.1-flash-lite-preview"]

def callgemini(content):
  response = client.models.generate_content(
    model=models[0], contents=content
  )
  return response.text

print(callgemini("tell me something about yourself"))