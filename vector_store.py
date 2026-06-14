import json
import chromadb
from chromadb.utils import embedding_functions
import os

class ComplianceVectorStore:
    def __init__(self, db_path="./chroma_db", regulations_file="mock_regulations.json"):
        self.db_path = db_path
        self.regulations_file = regulations_file
        self.client = chromadb.PersistentClient(path=self.db_path)
        # using a simple default embedding for local prototype
        self.ef = embedding_functions.DefaultEmbeddingFunction()
        self.collection = self.client.get_or_create_collection(
            name="regulations",
            embedding_function=self.ef
        )
        self._initialize_data()

    def _initialize_data(self):
        if self.collection.count() > 0:
            return

        print("initializing vector database with regulations...")
        if not os.path.exists(self.regulations_file):
            print(f"Error: {self.regulations_file} not found.")
            return

        with open(self.regulations_file, 'r') as f:
            regulations = json.load(f)

        documents = []
        metadatas = []
        ids = []

        for reg in regulations:
            documents.append(f"{reg['category']}: {reg['rule_text']}")
            metadatas.append({
                "id": reg["id"],
                "severity": reg["severity"],
                "check_type": reg["check_type"],
                "category": reg["category"],
                "rule_text": reg["rule_text"]
            })
            ids.append(reg["id"])

        self.collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        print(f"Added {len(documents)} regulations to ChromaDB.")

    def search_policies(self, query: str, n_results: int = 3):
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results
        )
        return results

    def get_all_deterministic_rules(self):
        if self.collection.count() == 0:
            return []
            
        results = self.collection.get(
            where={"check_type": "DETERMINISTIC"}
        )
        
        rules = []
        if results and "metadatas" in results and results["metadatas"]:
            for meta in results["metadatas"]:
                rules.append(meta)
        return rules

if __name__ == "__main__":
    store = ComplianceVectorStore()
