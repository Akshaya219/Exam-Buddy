import time
import requests
from pptx import Presentation

BASE_URL = "http://127.0.0.1:8000"

def run_tests():
    print("=" * 60)
    print("EXAM BUDDY FULL SYSTEM E2E TEST SUITE")
    print("=" * 60)

    # 1. Health check
    print("\n[TEST 1] System Health & Liveness Probe...")
    h = requests.get(f"{BASE_URL}/health", timeout=5).json()
    print("Health response:", h)
    assert h["status"] == "ok"
    assert h["ollama"]["available"] is True
    print("[PASS] System Health")

    # 2. General Chat query (No document loaded)
    print("\n[TEST 2] General Study Chat (No Document Loaded)...")
    start = time.time()
    res = requests.post(
        f"{BASE_URL}/api/v1/query",
        json={"question": "Explain active recall and how it helps students in revision.", "stream": False},
        timeout=300,
    ).json()
    dur = time.time() - start
    print(f"Latency: {dur:.2f}s | Retrieval Mode: {res.get('retrieval_mode')} | Model: {res.get('model')}")
    print("Response sample:", res.get("answer", "")[:300].encode('ascii', errors='ignore').decode('ascii'))
    assert res.get("model") == "qwen2.5-coder:7b"
    print("[PASS] General Chat")

    # 3. Create a sample PPTX lecture slide presentation & Ingest
    print("\n[TEST 3] Uploading & Ingesting PPTX Lecture Presentation...")
    prs = Presentation()
    slide1 = prs.slides.add_slide(prs.slide_layouts[0])
    slide1.shapes.title.text = "Unit 1: Fundamentals of Cell Biology"
    slide1.placeholders[1].text = "Cells are the foundational structure of all living organisms. Organelles manage energy, protein synthesis, and metabolism."

    slide2 = prs.slides.add_slide(prs.slide_layouts[1])
    slide2.shapes.title.text = "Key Concept: DNA Replication & Genetics"
    slide2.placeholders[1].text = "DNA helicase unwinds double-stranded DNA. DNA polymerase synthesizes complementary daughter strands."

    pptx_path = "scratch/test_presentation.pptx"
    prs.save(pptx_path)

    with open(pptx_path, "rb") as f:
        ingest_res = requests.post(
            f"{BASE_URL}/api/v1/ingest",
            files={"file": ("test_presentation.pptx", f, "application/vnd.openxmlformats-officedocument.presentationml.presentation")},
            timeout=60,
        ).json()
    print("Ingest response:", ingest_res)
    assert ingest_res.get("validation_status") == "success"
    doc_id = ingest_res.get("doc_id")
    print(f"[PASS] Ingestion (doc_id={doc_id})")

    # 4. RAG Query over PPTX Lecture Presentation
    print("\n[TEST 4] RAG Query over Ingested Lecture Slides...")
    start = time.time()
    rag_res = requests.post(
        f"{BASE_URL}/api/v1/query",
        json={"question": "What is the function of DNA polymerase during replication?", "doc_ids": [doc_id], "stream": False},
        timeout=300,
    ).json()
    dur = time.time() - start
    print(f"Latency: {dur:.2f}s | Confidence: {rag_res.get('confidence_score')}%")
    print("RAG Response sample:", rag_res.get("answer", "")[:300].encode('ascii', errors='ignore').decode('ascii'))
    print("Sources retrieved:", rag_res.get("sources"))
    assert len(rag_res.get("sources", [])) > 0
    print("[PASS] RAG Query")

    # 5. Quiz Generator
    print("\n[TEST 5] Practice Quiz Generator...")
    quiz_res = requests.post(
        f"{BASE_URL}/api/v1/study/quiz",
        json={"doc_ids": [doc_id], "num_questions": 3, "topic": "Cell Biology"},
        timeout=300,
    ).json()
    print("Quiz generated topic:", quiz_res.get("topic"))
    print("Questions count:", quiz_res.get("total_questions"))
    assert quiz_res.get("total_questions") >= 1
    print("Question 1 sample:", quiz_res.get("questions", [])[0])
    print("[PASS] Practice Quiz Generator")

    # 6. Flashcard Deck Generator
    print("\n[TEST 6] Flashcard Deck Generator...")
    flash_res = requests.post(
        f"{BASE_URL}/api/v1/study/flashcards",
        json={"doc_ids": [doc_id], "num_cards": 4, "topic": "Genetics & DNA"},
        timeout=300,
    ).json()
    print("Flashcards count:", flash_res.get("total_cards"))
    assert flash_res.get("total_cards") >= 1
    print("Card 1 sample:", flash_res.get("cards", [])[0])
    print("[PASS] Flashcard Deck Generator")

    # 7. Study Guide Generator
    print("\n[TEST 7] Executive Study Guide Generator...")
    guide_res = requests.post(
        f"{BASE_URL}/api/v1/study/guide",
        json={"doc_ids": [doc_id], "topic": "Cell Biology & Genetics"},
        timeout=300,
    ).json()
    print("Guide title:", guide_res.get("title"))
    print("Summary:", guide_res.get("summary")[:200].encode('ascii', errors='ignore').decode('ascii'))
    print("Key terms count:", len(guide_res.get("key_terms", [])))
    assert guide_res.get("title") is not None
    print("[PASS] Study Guide Generator")

    print("\n" + "=" * 60)
    print("ALL 7 E2E TESTS PASSED SUCCESSFULLY 100%!")
    print("=" * 60)

if __name__ == "__main__":
    run_tests()
