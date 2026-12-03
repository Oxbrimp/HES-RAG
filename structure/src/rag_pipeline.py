from datasets import load_dataset

# Relevant imports to handling Mistral Config.
from mistralai import Mistral
import os 
import bm25s # Used instead of bm25 as it would be too slow on corpus of this size


import faiss
import numpy as np 

# Used for generation of embeddings ( small model ) 
from sentence_transformers import SentenceTransformer

# ^^^ Properties for sentence transformer system ^^^
encoder = SentenceTransformer("BAAI/bge-small-en-v1.5") # small (english) model



import huggingface_hub

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
os.makedirs(DATA_DIR, exist_ok=True)


# Retrieval corpus construction
class CorpusBuilder:
    def __init__(self):
        self.documents = []

    def build(self, dataset):
        seen = set()

        for sample in dataset:
            titles = sample['context']['title']
            sentences = sample['context']['sentences']

            for title, sent_list in zip(titles, sentences):
                paragraph = " ".join(sent_list)

                key = (title, paragraph)
                if key not in seen:
                    seen.add(key)
                    self.documents.append(
                        {
                            "title" : title,
                            "text" : paragraph
                        }
                    )
        
        return self.documents


class HotPotDataLoader:
    def __init__(self, dataset_reference="hotpotqa/hotpot_qa"):
        self.dataset_link = dataset_reference
        self.dataset = load_dataset(self.dataset_link, "distractor")
    
        self.train_data = self.dataset["train"]
        self.validation_data = self.dataset["validation"]

    # Initalisation and loading of hotspot qa
    #dataset = load_dataset("hotpot_qa", "distractor")

    # Training & Validation data from dataset
    

    # Used as a test reference - call to query
    def get_sample(self, index, split="train"):
        if split == "train":
            data = self.train_data 
        elif split == "validation":
            data = self.validation_data
        
        else:
            raise ValueError(f"Unknown Dataset Split : {split}")
        
        if index < 0 or index >= len(data):
            raise IndexError("Dataset out of range")
        
        return data[index]

    def inspect_sample(self, index, split="train"):
        example = self.get_sample(index, split)

        print(f" \n  Question : {example['question']}")
        print(f" \n  Answer : {example['answer']}")
        print(f" \n  Supporting Information : ")
        
        for title, sentence_id in zip(example['supporting_facts']['title'],
        example['supporting_facts']['sent_id']):
            print(f"{title} (Sentence ID: {sentence_id})")
        
    
    def retrieve_dataset_size(self):
        return {"train" : len(self.train_data), "validation" : len(self.validation_data)}



    """
    def inspect_sample(self, index) -> None:
        print(self.train_data[query])
    
    def execute_sample_test(self, index) -> None:
        example = self.train_data[index]

        print("Question : %s" % example["question"])
        print("Answer : %s" % example["answer"])
        print("Supporting Evidence %s" % [example["supporting_facts"]])
    """


class RagPipeline:
    def __init__(self):
        self.data_loader = HotPotDataLoader()
        self.corpus_builder = CorpusBuilder()

        self.documents = None
        self.embeddings = None
        self.index = None

        self.corpus_texts = None
        self.bm25 = None 

        #self.corpus_texts = [f"{doc['title']} {doc['text']}" for doc in self.documents]
        #doc_ids, scores = self.bm25.retrieve(query_tokens, k=k)



        api_key = os.getenv("MISTRAL_API_KEY")

        if not api_key:
            raise ValueError("MISTRAL_API_KEY Environment not Found")
        
        self.client = Mistral(api_key=api_key)


        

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

    

    # BM25 Approach
    def build_embeddings(self):
        print("Generating Embeddings")

        self.embeddings = encoder.encode(
            self.corpus_texts,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
            batch_size=128, # Can look into adjusting for different eval. metrics
        )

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

    
    def initialise(self):
        self.build_corpus()

        if self.cache_exists():
            print("\n Loading Cached Embeddings & Index")
            self.load_embeddings()
            self.load_index()

        else:
            print("\n No Cache Found : Constructing Embeddings")
        

            self.build_embeddings()
            self.build_index()
            
            self.save_embeddings()
            self.save_index()


        self.build_bm25()
            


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

    answer = rag.generate_answer(question)
    print('\n Generated Answer : ')
    print(answer)

    print('\n Ideal Answer')
    print(sample['answer'])

    print("\n Supporting Titles : ")
    for title in sample["supporting_facts"]["title"]:
        print(title)