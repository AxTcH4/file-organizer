from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, PointStruct, Distance

class QdrantStorage:
    def __init__(self, url = "localhost:6633", collection="files", dim=3072):
        self.client = QdrantClient(url=url, timeout=30)
        self.collection = collection
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE)
            )

    def upsert(self, id, vector,payload):
        self.client.upsert(
            collection_name=self.collection,
            points=[PointStruct(id=id, vector=vector, payload = payload)
            ]
        )


    def search(self, query_vector):
        resp = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            with_payload=True,
            limit=200
        )

        contexts = []
        results = set()
        for response in resp.points:
            payload = getattr(response, "payload", None)
            text = payload.get("filename", None)
            if text:
                contexts.append(text)
                results.add(text)
        return {
            "contexts": contexts,
            "results": results
        }