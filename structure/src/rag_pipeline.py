from datasets import load_dataset

import huggingface_hub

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

        # :[

    def train(self):
        train_data = self.data_loader.train_data

        # WIP
        # Process dataset, Extract Documents, Generate Embeddings, Build Vector Index ( if needed ) 


    def test(self):
        validation_data = self.data_loader.validation_data

        # WIP 
        # Retrieve documents / Generates Answers / Evaluate Performance

# %!%!%! Experimental only for direct querying %!%!%!%
if __name__ == "__main__":
    #r_p = RagPipeline()
    #r_p.execute_sample_test(1) # Test pipeline on index 1 

    data_loader = HotPotDataLoader()
    print(data_loader.retrieve_dataset_size())
    data_loader.inspect_sample(1)