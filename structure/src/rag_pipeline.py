# Relevant imports to handling Mistral Config.
import os 
import bm25s # Used instead of bm25 as it would be too slow on corpus of this size

import time
import pickle
import torch
from hotpot_loader import HotPotDataLoader, CorpusBuilder

import faiss
import numpy as np 

# Used for generation of embeddings ( small model ) 
from sentence_transformers import SentenceTransformer

# ^^^ Properties for sentence transformer system ^^^
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print("Currently Running on Device %s" % device)


from evaluation_baselines import SEED, make_split, clean_title, rrf_fuse, hop_roles, normalize_answer, f1_score,clean_answer,normalise_example, load_examples_file, guard_dev



encoder = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device) # small (english) model

# For the purposes of speeding up embedding creation
if device == "cuda":
    encoder.half()

encoder.max_seq_length = 256


import huggingface_hub

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
os.makedirs(DATA_DIR, exist_ok=True)


class RagPipeline:
    def __init__(self):
        self.data_loader = HotPotDataLoader()
        self.corpus_builder = CorpusBuilder()

        self.documents = None
        self.embeddings = None
        self.index = None

        self.corpus_texts = None
        self.bm25 = None 
        self._client = None

        #self.corpus_texts = [f"{doc['title']} {doc['text']}" for doc in self.documents]
        #doc_ids, scores = self.bm25.retrieve(query_tokens, k=k)


    @property
    def client(self):
        if self._client is None:

            # Check for the optional API key.
            api_key = os.getenv("MISTRAL_API_KEY")

            if not api_key:
                raise RuntimeError(
                    "Mistral API key not configured. "
                    "Set MISTRAL_API_KEY to enable answer generation."
                )

            # Import Mistral only when needed.
            try:
                from mistralai import Mistral

            except ImportError as error:
                raise RuntimeError(
                    "Mistral package not installed. "
                    "Install it using: python -m pip install mistralai"
                ) from error

            self._client = Mistral(api_key=api_key)

        return self._client

        """
        api_key = os.getenv("MISTRAL_API_KEY")

        if not api_key:
            raise ValueError("MISTRAL_API_KEY Environment not Found")
        
        self.client = Mistral(api_key=api_key)
        """


        

    def build_corpus(self):
        print("Building Corpus Selection: \n")
        combined_dataset = list(self.data_loader.train_data) + list(self.data_loader.validation_data)

        self.documents = self.corpus_builder.build(combined_dataset)

        self.corpus_texts = [f"{doc['title']} {doc['text']}" for doc in self.documents]

        print(f"Corpus Size : {len(self.documents)}")

    """
    def build_embeddings(self):
        print("Generating Embeddings")

        #texts = [ doc["text"] for doc in self.documents]

        texts = [f"{doc['title']} {doc['text']}" for doc in self.documents]

        # Embedding normalised, and unit length (later under FAISS) will be evaluated 
        # Under Cosine Similarity
        embeddings = encoder.encode(texts, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True)
        self.embeddings = embeddings
    """

    ## Saving method for embeddings
    def save_embeddings(self, filename="embeddings.npy"):
        filepath = os.path.join(DATA_DIR, filename)
        np.save(filepath, self.embeddings)

        print("Saved Embeddings to %s" % filepath)

    def save_documents(self, filename="documents.pkl"):
        filepath = os.path.join(DATA_DIR, filename)
    
        with open(filepath, "wb") as f:
            pickle.dump(self.documents, f)
    
    def load_documents(self, filename="documents.pkl"):
        filepath = os.path.join(DATA_DIR, filename)

        with open(filepath, "rb") as f:
            self.documents = pickle.load(f)
        
        self.corpus_texts = [f"{doc['title']} {doc['text']}" for doc in self.documents]


    def load_embeddings(self, filename="embeddings.npy"):
        filepath = os.path.join(DATA_DIR, filename)
        self.embeddings = np.load(filepath)

        print("Loaded Embeddings from %s" % filepath)

    def save_index(self, filename="hotpot.index"):

        filepath = os.path.join(DATA_DIR, filename)

        faiss.write_index(self.index, filepath)
        print("Saved Index to %s" %filename)

    def load_index(self, filename="hotpot.index"):

        filepath = os.path.join(DATA_DIR, filename)

        self.index = faiss.read_index(filepath)
        print("Loaded Index from %s" %filename)

    

    def build_embeddings(self, chunk_size = 50000):
        print("Generating Embeddings")

        parts = []
        for start in range(0, len(self.corpus_texts),chunk_size):
            chunk = self.corpus_texts[start:start + chunk_size]
            parts.append(encoder.encode(
                chunk,
                show_progress_bar=True,
                convert_to_numpy=True,
                normalize_embeddings=True,
                batch_size=128, # Can look into adjusting for different eval. metrics
            )
        )

        self.embeddings = np.vstack(parts)

        """
        self.embeddings = encoder.encode(
            self.corpus_texts,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
            batch_size=128, # Can look into adjusting for different eval. metrics
        )
        """

    def build_bm25(self):
        print("Building BM25 Index")

        corpus_tokens = bm25s.tokenize(self.corpus_texts, stopwords="en")
        self.bm25 = bm25s.BM25()
        self.bm25.index(corpus_tokens)
    

    # top k=5 : adjust for metrics(?)
    def retrieve_bm25(self, question, k=5):
        query_tokens = bm25s.tokenize(question, stopwords="en")
        doc_ids, scores = self.bm25.retrieve(query_tokens, k=k)

        return [
            {"document" : self.documents[idx], "score" : float(score)}
            for idx, score in zip(doc_ids[0], scores[0])
        ]



    # Generating allocated indexes for elements
    def build_index(self):
        print("BUILDING FAISS Indx")
        dimension  = self.embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dimension)

        self.index.add(self.embeddings.astype("float32"))

        print(f"Indexed {self.index.ntotal} documents")

    # For querying and getting the index
    def retrieve(self, question, k = 5):
        query_embedding = encoder.encode(question, convert_to_numpy=True, normalize_embeddings=True)

        scores, indices = self.index.search(np.array([query_embedding]).astype("float32"),k)

        retrieved_documents = []

        for score, idx in zip(scores[0], indices[0]):
            retrieved_documents.append(
                {
                    "document" : self.documents[idx],
                    "score" : float(score)
                }
            )

        #for idx in indices[0]:
        #    retrieved_documents.append(self.documents[idx])

        return retrieved_documents

    def build_prompt(self, question, documents):
        # ( query & passage ) 
        context = "\n".join([f"{doc['title']} : {doc['text']}" for doc in documents])

        # Answer question using only retrieved context
        # Few-Shot Prompt answering technique on LLM
        return f""" 

        You are a multi-hop question answering system, using the provided context given only.
        If the answer cannot be determined from the context, respond with : "Insufficient Information"

        Context : {context}
        Question : {question}
        Answer : 

        """
    
    def generate_answer(self, question, k = 5):
        retrieved_documents = self.retrieve(question, k)
        docs = [item['document'] for item in retrieved_documents]

        prompt = self.build_prompt(question, docs)
        # Alternative
        #response = self.client.chat.complete(model="mistral-large-latest", 

        response = self.client.chat.complete(model="mistral-small-latest", 
            messages = [
                {
                    "role" : "user", 
                    "content" : prompt
                }
            ]
        )

        return response.choices[0].message.content

    def inspect_retrieval(self, question, k = 5):
        docs = self.retrieve(question, k)
        print(f"\n Question : {question}\n")
        
        for i, item in enumerate(docs, 1):
            doc = item['document']
            score = item['score']

            print(f"{i} : {doc['title']} "
            f"(Score : {score:.4f})")


            print(doc['text'][:200])
            print("---- ---- ---- ----")


    # [!] Current setup means both must exist
    def cache_exists(self):
        embeddings_file = os.path.join(DATA_DIR, "embeddings.npy")
        index_file = os.path.join(DATA_DIR, "hotpot.index")

        return (os.path.exists(embeddings_file) and os.path.exists(index_file))

    def documents_exist(self):
        filepath = os.path.join(DATA_DIR, "documents.pkl")
        
        return os.path.exists(filepath)


    def save_bm25(self, directory="bm25_index"):
        path = os.path.join(DATA_DIR, directory)
        self.bm25.save(path)

        print("Saved BM25 to %s" % path)
    
    def load_bm25(self, directory="bm25_index"):
        path = os.path.join(DATA_DIR, directory)

        self.bm25 = bm25s.BM25.load(path)
        print("Loaded BM25 from %s" % path)
    
    def bm25_exists(self):
        path = os.path.join(DATA_DIR, "bm25_index")
        return os.path.exists(path)

    def initialise(self):
        #self.build_corpus()


        if self.documents_exist():
            print("Loading Cached Documents")
            self.load_documents()
            print("Loaded %s Documents" % len(self.documents))
        else:
            print("Building Corpus")
            self.build_corpus()

            print(f"Documents {len(self.documents)}")
            print("Unique Titles Entail : \n")
            print(f"{len(set(doc['title'] for doc in self.documents))}")

            self.save_documents()


        if self.cache_exists():
            print("\n Loading Cached Embeddings & Index")
            self.load_embeddings()
            self.load_index()

        else:
            print("\n No Cache Found : Constructing Embeddings")
        

            start = time.time()
            self.build_embeddings()

            print(f"Embedding Process elapsed : {time.time() - start:.2f} s")

            self.build_index()
            
            self.save_embeddings()
            self.save_index()


        #self.build_bm25()
            
        if self.bm25_exists():
            print("Loading BM25 Index")
            self.load_bm25()
        else:
            print("Building BM25 Index")
        
            start = time.time()
            self.build_bm25()

            print(f"BM25 Evaluation elapsed : {time.time() - start:.2f} seconds")

            self.save_bm25()

    def dense_ids(self,  questions, k):
        query = encoder.encode(list(questions), batch_size = 128, convert_to_numpy=True,
                               normalize_embeddings=True, show_progress_bar=False).astype("float32")
        scores, ids = self.index.search(query,k)

        return ids, scores

    def bm25_ids(self, questions, k):
        query_target = bm25s.tokenize(list(questions), stopwords="en", show_progress=True)
        ids,scores= self.bm25.retrieve(query_target, k=k, show_progress=False)
        return ids, scores

    """
    def train(self):
        train_data = self.data_loader.train_data

        # WIP
        # Process dataset, Extract Documents, Generate Embeddings, Build Vector Index ( if needed ) 


    def test(self):
        validation_data = self.data_loader.validation_data

        # WIP 
        # Retrieve documents / Generates Answers / Evaluate Performance
    """





# %!%!%! Experimental only for direct querying %!%!%!%
if __name__ == "__main__":
    #r_p = RagPipeline()
    #r_p.execute_sample_test(1) # Test pipeline on index 1 

    #data_loader = HotPotDataLoader()
    #print(data_loader.retrieve_dataset_size())
    #data_loader.inspect_sample(1)

    rag = RagPipeline()
    rag.initialise()

    sample = rag.data_loader.get_sample(1) # For Testing only
    question = sample['question']


    rag.inspect_retrieval(question)


    #answer = rag.generate_answer(question)
    
    if os.getenv("MISTRAL_API_KEY"):

        try:
            answer = rag.generate_answer(question)

            print("\nGenerated Answer:")
            print(answer)

        except (ImportError, RuntimeError) as error:

            print(
                "\nSkipping Mistral answer generation:",
                error
            )

    else:

        print(
            "\nMISTRAL_API_KEY not configured. "
            "Skipping optional Mistral answer generation."
        )


    print("\nIdeal Answer:")
    print(sample["answer"])

    print("\nSupporting Titles:")

    for title in sample["supporting_facts"]["title"]:
        print(title)