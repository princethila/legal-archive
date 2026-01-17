from fastapi import FastAPI, Body
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime, timedelta
from database import store
import json
from typing import Optional, List, Dict, Any

app = FastAPI()

# IMPORTANT: This allows your Next.js app (on port 3000)
# to talk to this API (on port 8000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/api/search")
async def search(payload: dict = Body(...)):
    query = payload.get("query", "")
    if not query:
        return []
    query_embedding = store.generate_embedding(query)
    filter_dict: Dict[str, Any] = None

    # Search with optional filtering
    results = store.collection.query(
        query_embeddings=[query_embedding],
        n_results=5,
        where=filter_dict  # e.g., {"category_l1": "Labour Law"}
    )
    # raw = store.search_similar(query)

    # We flatten the ChromaDB list-of-lists into a clean JSON for the Frontend
    formatted = []
    docs = results['documents'][0]
    distances = results['distances'][0]
    metas = results['metadatas'][0]

    for d, m in zip(docs, metas):
        data = json.loads(d) if isinstance(d, str) else d
        formatted.append({
            "distance": distances,
            "title": data.get('case_name', 'Untitled Case'),
            "year": m.get('year', '2024'),
            "cat": m.get('category_l1', 'General'),
            "cat_l2": m.get('category_l2', 'N/A'),  # Added Level 2
            "cat_l3": m.get('category_l3', 'N/A'),  # Added Level 3
            "facts": data.get('sections', {}).get('facts', 'No facts available.'),
            "conclusion": data.get('sections', {}).get('conclusion', 'No conclusion available.')
        })
    return formatted


@app.post("/api/discover")
async def discover(payload: dict = Body(...)):
    date_range = payload.get("date_range", "30d")

    cutoff = None
    if date_range == "5d":
        cutoff = datetime.now() - timedelta(days=5)
    elif date_range == "30d":
        cutoff = datetime.now() - timedelta(days=30)
    # elif date_range == "quarter":
    #     cutoff = datetime.now() - timedelta(days=90)
    else:
        cutoff = datetime.now() - timedelta(days=190)

    where = build_where(payload)

    if where:
        results = store.collection.get(where=where)
    else:
        results = store.collection.get()

    rows = []

    for doc, meta in zip(results["documents"], results["metadatas"]):
        data = json.loads(doc)
        date_str = data.get("date")

        if cutoff and date_str:
            try:
                if datetime.fromisoformat(date_str) < cutoff:
                    continue
            except:
                pass

        rows.append({
            "id": meta.get("citation"),
            "title": data.get("case_name"),
            "category": meta.get("category_l1"),
            "court": meta.get("court"),
            "views": 0,
            "trending": False,
            "date": date_str
        })

    rows.sort(key=lambda x: x["date"] or "", reverse=True)
    return rows


@app.get("/api/discovery")
async def get_all_judgements():
    # Retrieve all entries from the vector store
    results = store.collection.get(include=["metadatas", "documents"])

    rows = []

    # Iterate through documents and metadata
    for doc, meta in zip(results["documents"], results["metadatas"]):
        try:
            # Parse the actual case data stored in the document string
            data = json.loads(doc)
        except Exception:
            data = {}

        # Construct the table row object
        rows.append({
            "id": meta.get("citation") or "N/A",
            "title": data.get("case_name") or "Untitled Case",
            "category": meta.get("category_l1") or "General",
            "court": meta.get("court") or "Unknown Court",
            "views": meta.get("views", 0),
            # Logic for your 'fire' emoji
            "trending": meta.get("views", 0) > 50,
            "date": data.get("date") or "2024-01-01"
        })

    # Sort globally by date: newest first
    rows.sort(key=lambda x: x["date"], reverse=True)

    return rows


def build_where(filters: Optional[Dict]):
    if not filters:
        return None

    clauses = []

    if filters.get("court"):
        clauses.append({"court": {"$eq": filters["court"]}})

    if filters.get("law_type"):
        clauses.append({"category_l1": {"$eq": filters["law_type"]}})

    if not clauses:
        return None

    if len(clauses) == 1:
        return clauses[0]

    return {"$and": clauses}


@app.get("/api/case/{citation}")
async def get_case(citation: str):
    judgment = store.get_by_citation(citation)
    if not judgment:
        return {"error": "Case not found"}
    return judgment


@app.get("/api/case/{citation}/similar")
async def similar_cases(citation: str):
    judgment = store.get_by_citation(citation)
    if not judgment:
        return []

    search_text = store.prepare_search_text(judgment)
    results = store.search_similar(search_text, n_results=5)

    similar = []
    for doc, meta, dist in zip(
        results["documents"],
        results["metadatas"],
        results["distances"]
    ):
        similar.append({
            "citation": meta.get("citation"),
            "title": doc.get("case_name"),
            "similarity": round((1 - dist) * 100, 1)
        })

    return similar


@app.get("/api/filters")
async def get_filters():
    all_data = store.collection.get(include=["metadatas"])
    metadatas = all_data["metadatas"]

    courts = set()
    categories_l1 = set()
    categories_l2 = set()

    for m in metadatas:
        if m.get("court"):
            courts.add(m["court"])
        if m.get("category_l1"):
            categories_l1.add(m["category_l1"])
        if m.get("category_l2"):
            categories_l2.add(m["category_l2"])

    return {
        "courts": sorted(courts),
        "law_types": sorted(categories_l1),
        "law_subtypes": sorted(categories_l2)
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
