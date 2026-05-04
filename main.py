from google import genai
import os
from dotenv import load_dotenv
import sys
from helpers.Embedder import Embedder 
from helpers.QdrantStorage import QdrantStorage
from utils import loading, ASCII, success, common_folders
from agent.agent import Agent

load_dotenv()
client = genai.Client(api_key=os.getenv("GENAI_API_KEY"))
qdrant = QdrantStorage()


def main():
    loading (message="Welcome to file organizer. Let's get you started")
    print(ASCII)
    print("\r" + " " * 30 + "\r")
    
    while True:
        print("[FILE_ORGANIZER]: Which folder do you want to organize (Press Q to quit)")
        for key, path in common_folders.items():
            print(f"  {key}. {path.name}")
        print("  5. Other")
        print("  q. Quit")
        
        sys.stdin.flush()
        choice = input("Enter number: ")
        
        if choice.lower() == "q":
            print("Bye!")
            break

        if choice == "5":
            folder = input("Enter path: ")
            if not os.path.exists(folder):
                print("Invalid path")
                continue
        else:
            folder = common_folders.get(choice)
            if not folder:
                print("Invalid choice")
                continue

        loading(message=f"Indexing {folder}")
        Embedder.indexFolder(client, qdrant, folder)
        success(message="Folder Indexed")

        prompt = input("[FILE_ORGANIZER]: What do you wanna do inside the folder?\n [YOU]: ")
        embedded = Embedder.embed(client, prompt).embeddings[0].values
        success(message="Prompt Embedded")
        
        results = qdrant.search(embedded)

        agent = Agent()
        folder_clean = str(folder).replace("\\", "/")
        contexts = [c.replace("\\", "/") if isinstance(c, str) else c for c in results["contexts"]]

        while True:
            loading(message="Analyzing contexts...")
            response = agent.run(contexts=contexts, prompt=prompt, folder=folder_clean)
            # print(f"\nAgent: {response}")
            
            prompt = input("\n[YOU]: ")
            if prompt.lower() in ["q", "quit", "exit", "done"]:
                print("Bye!")
                break

if __name__ == "__main__":
    main()