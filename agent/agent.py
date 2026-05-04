from agent.tools import create_folder, move_file
from langchain_google_genai import ChatGoogleGenerativeAI
import os
from langchain_groq import ChatGroq
from agent.graph import build_graph
from langchain_core.messages import HumanMessage

class Agent():
    def __init__(self):
        # self.llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", google_api_key=os.getenv("GEMINI_API_KEY"), verbose=True)
        self.llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=os.getenv("GROQ_API_KEY"), verbose=True)
        self.tools = [create_folder, move_file]
        self.llm_with_tools = self.llm.bind_tools(self.tools)
        self.history = []
        self.app = build_graph(self.llm_with_tools)
    


    def run(self, prompt, contexts, folder):
        if not self.history:
            # first message includes context
            content = f"""
            You are a file organizer assistant.
            Base folder: {folder}
            Files found: {contexts}
            User instruction: {prompt}
            """
        else:
            # subsequent messages are just the user prompt
            content = prompt
        
        self.history.append(HumanMessage(content=content))
        result = self.app.invoke({"messages": self.history})
        self.history = result["messages"]  # update history with full conversation
        return result["messages"][-1].content