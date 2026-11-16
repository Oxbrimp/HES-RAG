from datasets import load_dataset


class RagPipeline:
    def __init__(self, dataset_reference):
        self.dataset_link = dataset_reference
    
    # Initalisation and loading of hotspot qa
    #dataset = load_dataset("hotpot_qa", "distractor")
    dataset = load_dataset("hotpot_qa", "fullwiki")

    # Training & Validation data from dataset
    train_data = dataset["train"]
    validation_data = dataset["validation"]

    # Used as a test reference - call to query
    def inspect_sample(self, index) -> None:
        print(train_data[query])
    
    def execute_sample_test(self, index) -> None:
        example = train_data[index]

        print("Question : %s" % example["question"])
        print("Answer : %s" % example["answer"])
        print("Supporting Evidence %s" % [example["supporting_facts"]])



    


    



# %!%!%! Experimental only for direct querying %!%!%!%
if __name__ == "__main__":
    r_p = RagPipeline()
    r_p.execute_sample_test(1) # Test pipeline on index 1 