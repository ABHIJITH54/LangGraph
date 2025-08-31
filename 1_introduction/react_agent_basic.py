from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import TavilySearchResults
from dotenv import load_dotenv
from langchain.agents import tool,initialize_agent
from datetime import datetime

load_dotenv()
llm=ChatGoogleGenerativeAI(model="gemini-2.5-flash")
search_tool=TavilySearchResults(search_depth="basic")
@tool
def getdatetime(format: str="%Y-%m-%d %H:%M:%S"):
    """Returns the current date and time in the specified format"""
    current_time=datetime.now()
    format_time=current_time.strftime(format)
    return format_time
tool=[search_tool,getdatetime]
agent=initialize_agent(tools=tool,llm=llm,agent="zero-shot-react-description",verbose=True)
agent.invoke("When was the ISRO last launch and how much days it is from this instant")