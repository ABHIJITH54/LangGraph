from pydantic import BaseModel,Field
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

llm=ChatGoogleGenerativeAI(model="gemini-2.5-flash")

class country(BaseModel):
    """Information About a Country"""
    name: str=Field(description="Name of country")
    language: str=Field(description="Language of country")
    capital: str=Field(description="Capital of country")

structured_llm=llm.with_structured_output(country)
structured_llm

structured_llm.invoke("Tell me about France")