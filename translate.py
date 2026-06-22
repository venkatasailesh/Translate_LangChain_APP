import os
import nest_asyncio
from fastapi import FastAPI
from langserve import add_routes
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import uvicorn

# Load config
load_dotenv()

# Initialize Tracing
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "my first app"

app = FastAPI(title="LangChain Server")

# Initialize Model
model = ChatOpenAI(
    model="openai/gpt-3.5-turbo",
    openai_api_key=os.getenv('OPEN_ROUTER_API_KEY'),
    base_url="https://openrouter.ai/api/v1"
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "Translate the following into {language}:"),
    ("user", "{text}")
])

chain = prompt | model | StrOutputParser()

add_routes(app, chain, path="/chain")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)