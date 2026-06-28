import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# Corrected path for .env file
load_dotenv('/content/.env')

os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = os.getenv('LANGSMITH_RAG_API_KEY', '')
os.environ["LANGCHAIN_PROJECT"] = "FirstRagProject"
os.environ["HF_TOKEN"]= os.getenv('HF_TOKEN','')


api_key = os.getenv('OPEN_ROUTER_API_KEY')

if api_key:
    model = ChatOpenAI(
        model="openai/gpt-3.5-turbo",
        openai_api_key=api_key,
        base_url="https://openrouter.ai/api/v1"
    )

from langchain_community.document_loaders import WebBaseLoader

# URL of the documentation
doc_url = "https://developer.mozilla.org/en-US/docs/Learn_web_development/Core/Frameworks_libraries/React_getting_started"

# Initialize WebBaseLoader with the URL
loader = WebBaseLoader(doc_url)

# Load the document
raw_documents = loader.load()


##embeddings
from langchain_huggingface import HuggingFaceEmbeddings
embeddings = HuggingFaceEmbeddings(model="all-MiniLM-L6-v2")

# Document Splitting
# Corrected import path for RecursiveCharacterTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunked_documents = text_splitter.split_documents(raw_documents)


# vector Stores
from langchain_chroma import Chroma
vectorstore = Chroma.from_documents(documents=chunked_documents, embedding=embeddings)

from langchain_core.runnables import RunnablePassthrough

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 1}
)

# Redefine the prompt to directly accept 'question' and 'context'
prompt = ChatPromptTemplate.from_messages(
    [
        ("human", "Answer this question using the provided context only.\nQuestion: {question}\nContext: {context}")
    ]
)

rag_chain ={"context":retriever,"question":RunnablePassthrough()}| prompt | model | StrOutputParser()
response= rag_chain.invoke("react is lib or framework?")
print(response)