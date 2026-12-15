

from datasets import load_dataset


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
                            "text" : paragraph,
                            "sentences": list(sent_list)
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