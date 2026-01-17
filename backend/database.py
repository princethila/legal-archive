import chromadb
from chromadb.config import Settings
import ollama
import json
import os
from typing import List, Dict, Any


class JudgmentVectorStore:
    """
    Manages judgment embeddings and similarity search using ChromaDB.
    """

    def __init__(self, persist_directory: str = "/Users/princemredlana/Desktop/randomtests/legal-llm/database/chroma_db"):
        """
        Initialize ChromaDB with persistence.

        Args:
            persist_directory: Path to store the database
        """
        self.persist_directory = persist_directory

        # Create directory if it doesn't exist
        os.makedirs(persist_directory, exist_ok=True)

        # Initialize ChromaDB client with persistence
        self.client = chromadb.PersistentClient(path=persist_directory)

        # Create or get collection
        self.collection = self.client.get_or_create_collection(
            name="legal_judgments",
            metadata={
                "hnsw:space": "cosine",  # Use cosine similarity
                "description": "Labour Appeal Court judgments with FIPAC summaries"
            }
        )

        print(f"ChromaDB initialized at: {persist_directory}")
        print(f"Collection size: {self.collection.count()} documents")

    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embeddings using Ollama's nomic-embed-text model.

        Args:
            text: Text to embed

        Returns:
            List of floats representing the embedding vector
        """
        try:
            response = ollama.embeddings(
                model="nomic-embed-text",
                prompt=text
            )
            return response["embedding"]
        except Exception as e:
            print(f"Error generating embedding: {e}")
            raise

    def prepare_search_text(self, judgment: Dict[str, Any]) -> str:
        """
        Prepare optimized text for embedding generation.
        Combines the most relevant parts for similarity search.

        Args:
            judgment: Judgment dictionary with FIPAC sections

        Returns:
            Combined text for embedding
        """
        sections = judgment.get("sections", {})
        tags = judgment.get("tags", {})

        # Combine key sections for better semantic search
        # Facts + Issues are most important for similarity
        # Include tags for categorical matching
        search_text = f"""
                Case: {judgment.get('case_name', '')}
                Court: {judgment.get('court', '')}
                Category: {tags.get('level_1', '')} - {tags.get('level_2', '')}
                Keywords: {', '.join(tags.get('level_3', []))}

                Facts:
                {sections.get('facts', '')}

                Issues:
                {sections.get('issues', '')}

                Principles:
                {sections.get('principles', '')}
                        """.strip()

        return search_text

    def add_judgment(self, judgment: Dict[str, Any]) -> bool:
        """
        Add a single judgment to the vector store.

        Args:
            judgment: Complete judgment dictionary

        Returns:
            True if successful, False otherwise
        """
        try:
            # Generate unique ID from citation
            doc_id = judgment.get(
                'citation', f"case_{judgment.get('year', '0000')}_{hash(judgment.get('case_name', ''))}")

            existing = self.collection.get(ids=[doc_id])
            if existing and existing['ids']:
                print(f"Skipping: {doc_id} already exists.")
                return True

            # Prepare search text and generate embedding
            search_text = self.prepare_search_text(judgment)
            embedding = self.generate_embedding(search_text)

            # Prepare metadata (ChromaDB has limits on metadata size)
            # Store essential info, keep full judgment in document
            metadata = {
                "case_name": judgment.get('case_name', ''),
                "citation": judgment.get('citation', ''),
                "court": judgment.get('court', ''),
                "year": str(judgment.get('year', '')),
                "date": judgment.get('date', ''),
                "url": judgment.get('url', ''),
                # Tags for filtering
                "category_l1": judgment.get('tags', {}).get('level_1', ''),
                "category_l2": judgment.get('tags', {}).get('level_2', ''),
                "keywords": ','.join(judgment.get('tags', {}).get('level_3', [])),
                # Parties
                "applicants": ','.join(judgment.get('parties', {}).get('applicants', [])),
                "respondents": ','.join(judgment.get('parties', {}).get('respondents', [])),
                "judges": ','.join(judgment.get('coram', []))
            }

            # Store full judgment as JSON string in document
            # This allows retrieval of complete judgment data
            document = json.dumps(judgment, ensure_ascii=False)

            # Add to ChromaDB
            self.collection.add(
                ids=[doc_id],
                embeddings=[embedding],
                documents=[document],
                metadatas=[metadata]
            )

            print(
                f"✓ Added: {judgment.get('case_name', 'Unknown')} ({judgment.get('citation', 'No citation')})")
            return True

        except Exception as e:
            print(
                f"✗ Error adding {judgment.get('case_name', 'Unknown')}: {e}")
            return False

    def add_judgments_batch(self, judgments: List[Dict[str, Any]], batch_size: int = 10):
        """
        Add multiple judgments in batches for better performance.

        Args:
            judgments: List of judgment dictionaries
            batch_size: Number of judgments to process at once
        """
        total = len(judgments)
        successful = 0
        failed = 0

        print(f"\n{'='*60}")
        print(f"Starting batch import of {total} judgments")
        print(f"{'='*60}\n")

        for i in range(0, total, batch_size):
            batch = judgments[i:i+batch_size]

            print(
                f"Processing batch {i//batch_size + 1} ({i+1}-{min(i+batch_size, total)} of {total})")

            for judgment in batch:
                if self.add_judgment(judgment):
                    successful += 1
                else:
                    failed += 1

            # Progress update
            progress = (i + batch_size) / total * 100
            print(
                f"Progress: {min(progress, 100):.1f}% | Success: {successful} | Failed: {failed}\n")

        print(f"\n{'='*60}")
        print(f"Import complete!")
        print(f"Successfully added: {successful}")
        print(f"Failed: {failed}")
        print(f"Total in database: {self.collection.count()}")
        print(f"{'='*60}\n")

    def search_similar(
        self,
        query_text: str,
        n_results: int = 10,
        filter_dict: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Search for similar judgments using semantic similarity.

        Args:
            query_text: The case facts or query to search for
            n_results: Number of results to return
            filter_dict: Optional metadata filters (e.g., {"category_l1": "Labour Law"})

        Returns:
            Dictionary with results including documents, metadatas, distances
        """
        # Generate embedding for query
        query_embedding = self.generate_embedding(query_text)

        # Search with optional filtering
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=filter_dict  # e.g., {"category_l1": "Labour Law"}
        )

        # Parse document JSONs back to dictionaries
        parsed_results = {
            "ids": results["ids"][0],
            "distances": results["distances"][0],
            "metadatas": results["metadatas"][0],
            "documents": []
        }

        for doc_json in results["documents"][0]:
            parsed_results["documents"].append(json.loads(doc_json))

        return parsed_results

    def get_by_citation(self, citation: str) -> Dict[str, Any]:
        """
        Retrieve a specific judgment by its citation.

        Args:
            citation: The case citation

        Returns:
            Judgment dictionary or None if not found
        """
        results = self.collection.get(
            where={"citation": citation}
        )

        if results and results["documents"]:
            return json.loads(results["documents"][0])
        return None

    def get_all_tags(self) -> Dict[str, List[str]]:
        """
        Get all unique tags from the database for filtering UI.

        Returns:
            Dictionary with level_1, level_2, level_3 tag lists
        """
        # Get all metadata
        all_data = self.collection.get()
        metadatas = all_data["metadatas"]

        tags = {
            "level_1": set(),
            "level_2": set(),
            "level_3": set()
        }

        for metadata in metadatas:
            if metadata.get("category_l1"):
                tags["level_1"].add(metadata["category_l1"])
            if metadata.get("category_l2"):
                tags["level_2"].add(metadata["category_l2"])
            if metadata.get("keywords"):
                for keyword in metadata["keywords"].split(","):
                    if keyword.strip():
                        tags["level_3"].add(keyword.strip())

        return {
            "level_1": sorted(list(tags["level_1"])),
            "level_2": sorted(list(tags["level_2"])),
            "level_3": sorted(list(tags["level_3"]))
        }

    def delete_all(self):
        """
        Delete all judgments from the collection (use with caution!).
        """
        # Get all IDs
        all_ids = self.collection.get()["ids"]
        if all_ids:
            self.collection.delete(ids=all_ids)
            print(f"Deleted {len(all_ids)} documents from collection")
        else:
            print("Collection is already empty")


store = JudgmentVectorStore()
