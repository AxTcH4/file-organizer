import os

class Embedder:
    @staticmethod
    def embed (client, raw_content):
        return client.models.embed_content(model="models/gemini-embedding-001", contents=raw_content)
    
    @staticmethod
    def indexFolder(client, qdrant, folder):
        with os.scandir(folder) as entries:
            for i, entry in enumerate(entries):
                if entry.is_file():
                    vector = Embedder.embed(client, entry.name).embeddings[0].values
                    qdrant.upsert(
                        id=i,
                        vector=vector,
                        payload={"filename": entry.name, "path": entry.path, "type": entry.name.split(".")[-1]}
                    )
