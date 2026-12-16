import pickle, json
import faiss, numpy as np
from sentence_transformers import SentenceTransformer
from structure.src.reader import model

DOCS = "path_to_documents.pkl"
INDEX = "path_to_hotpot.index"
ADAPTER = "e-p-i-t-o-m-e/reader-5k-mix80-s55"

# loading saved retrieval index and fine-tuned llm reader
documents = pickle.load(open(DOCS, "rb"))
index = faiss.read_index(INDEX)
encoder = SentenceTransformer("BAAI/bge-small-en-v1.5")
reader, tokenizer = model.load_reader(ADAPTER)


# formats retrieved documents into llm reader input
def from_retrieved(q_id, question, docs, k=5):
    paragraphs = []
    for doc in docs[:k]:
        sentences = doc["sentences"]
        paragraphs.append({"title": doc["title"], "sentences": list(sentences)})
    return {"id": q_id, "question": question, "paragraphs": paragraphs, "case": "retrieved", "type": ""}


# full pipeline run 
#   question -> retrieve -> reader
def ask(question, k=5):
    q = encoder.encode(question, convert_to_numpy=True, normalize_embeddings=True)
    _, ids = index.search(np.array([q], dtype="float32"), k)
    docs = [documents[i] for i in ids[0]]
    row = from_retrieved("q", question, docs, k=k)
    return next(model.answer(reader, tokenizer, [row]))["reply"]


reply = ask("Were Scott Derrickson and Ed Wood of the same nationality?")
print(reply)
print(json.loads(reply)["answer"])
