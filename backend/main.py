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
    query_text = payload.get("query", "")
    case_id_from_url = payload.get("case_id")  # This is actually the citation

    query_embedding = None

    if case_id_from_url:
        # 1. FIND THE REAL DB_ID: Query by metadata 'id' (the citation)
        # We use .get with a 'where' filter because we don't know the hash-id yet
        lookup = store.collection.get(
            where={"citation": case_id_from_url},
            include=["documents", "metadatas"]
        )

        if lookup['documents']:
            # print(f"citation found: {lookup}")
            # Found the anchor case!
            doc_str = lookup['documents'][0]
            doc = json.loads(doc_str) if isinstance(doc_str, str) else doc_str

            # 2. PREPARE RICH TEXT: Use your FIPAC-aware function
            rich_query = store.prepare_search_text(doc)
            query_embedding = store.generate_embedding(rich_query)
        else:
            # print(f"citation not found: {case_id_from_url}")
            # Fallback: if citation isn't found, just embed the citation string itself
            query_embedding = store.generate_embedding(case_id_from_url)

    else:
        # print(f"did not find case: {query_text}")
        # Standard text search from the main search bar
        query_embedding = store.generate_embedding(query_text)

    # 3. EXECUTE SIMILARITY SEARCH
    results = store.collection.query(
        query_embeddings=[query_embedding],
        n_results=6,
        include=["documents", "metadatas", "distances"]
    )

    formatted = []
    for d, m, dist in zip(results['documents'][0], results['metadatas'][0], results['distances'][0]):
        # Skip the case we are currently looking at
        if m.get('citation') == case_id_from_url:
            continue

        data = json.loads(d) if isinstance(d, str) else d
        formatted.append({
            # This returns the citation for the next URL
            "id": m.get('citation'),
            "relevance": calculate_relevance(dist),
            "title": data.get('case_name', 'Untitled'),
            "year": m.get('year', 'N/A'),
            "facts": data.get('sections', {}).get('facts', '')[:180] + "..."
        })

    return formatted[:5]


def calculate_relevance(distance):
    # ChromaDB distances: 0 is identical, >1 is different
    # We map this to a 0-100% scale
    score = max(0, 100 - (distance * 100))
    return f"{round(score, 1)}%"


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
            "date": date_str,
            "sections": data.get("sections")
        })

    rows.sort(key=lambda x: x["date"] or "", reverse=True)
    return rows


@app.get("/api/case/{case_id}")
async def get_case(case_id: str):
    # Fetch by ID from ChromaDB
    result = store.collection.get(ids=[case_id])

    if not result['documents']:
        return {"error": "Case not found"}

    doc = json.loads(result['documents'][0])
    meta = result['metadatas'][0]

    # Structure it for the FIPAC view
    sections = doc.get('sections', {})
    return {
        "id": case_id,
        "title": doc.get('case_name', 'Untitled'),
        "citation": meta.get('citation', 'N/A'),
        "year": meta.get('year', 'N/A'),
        "fipac": {
            "facts": sections.get('facts', 'No facts indexed.'),
            "issues": sections.get('issues', 'No issues indexed.'),
            "principles": sections.get('principles', 'No principles indexed.'),
            "application": sections.get('application', 'No application indexed.'),
            "conclusion": sections.get('conclusion') or sections.get('order') or "No conclusion indexed."
        }
    }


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
