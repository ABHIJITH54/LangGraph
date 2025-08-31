from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import tool,create_react_agent
import datetime
from langchain import hub
from dotenv import load_dotenv
from langchain_tavily import TavilySearch

load_dotenv()

llm=ChatGoogleGenerativeAI(model="gemini-2.0-flash")

search_tool=TavilySearch(search_depth="basic")
@tool
def getdatetime(format: str="%Y-%m-%d %H:%M:%S"):
    """Returns the current date and time in the specified format"""
    current_time=datetime.datetime.now()
    format_time=current_time.strftime(format)
    return format_time
tools=[search_tool,getdatetime]

react_prompt=hub.pull("hwchase17/react")

react_agent_runnable=create_react_agent(tools=tools,llm=llm,prompt=react_prompt)