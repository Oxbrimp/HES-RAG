from typing import Literal
import os, json
from pathlib import Path

from .hotpot_loader import HotPotDataLoader
from .llm_client import LLMClient, MODELS
from .utils import process_supporting_facts, f1_score

file_dir = Path(__file__).resolve().parent
OUTPUT_FOLDER = file_dir.parent / "outputs"

class PromptPipeline:

    def __init__(self, llm_client: LLMClient):
        self.data_loader = HotPotDataLoader()
        self.client: LLMClient = llm_client

    def create_prompt(self, question, documents=None):

        context = ""
        if documents:
            # ( query & passage ) 
            context = "\n".join([f"{title} : {documents[title]}" for title in documents])

        # Answer question using only retrieved context
        # Few-Shot Prompt answering technique on LLM
        return f""" 

        You are a precise question-answering system.

        Your task is to answer questions using ONLY the supplied context.

        RULES:
        1. Answer the question directly and concisely.
        2. Do not provide explanations, reasoning, introductions or conclusions.
        3. Do not repeat the question.
        4. Do not include phrases such as "Based on the context" or "The answer is".
        5. Do not introduce information that is not supported by the context.
        6. If the context does not contain sufficient information to answer,
        respond exactly: "Insufficient Information"
        7. Keep answers as short as possible while remaining complete.
        8. Return ONLY the answer. No markdown or additional commentary.

        The answer should generally be a name, date, location, number,
        short phrase or a single concise sentence.

        Examples:
            Question: What is the capital of France?
            Answer: Paris

            Question: Who wrote Hamlet?
            Answer: William Shakespeare
        
        Context : {context}
        Question : {question}
        Answer : 

        """

    def ask_model(self, question, supporting_facts):

        response = self.client.generate(
            self.create_prompt(question, supporting_facts)
        )

        return response

    def run(self, dataset_split: Literal['train', 'validation'], limit=10):

        predictions = {}

        validation_size = len(
            self.data_loader.validation_data
        )

        correct_answers = {}

        sample_size = min(validation_size, limit)

        for i in range(sample_size):

            sample = self.data_loader.get_sample(
                i,
                split=dataset_split
            )
            supporting_facts = process_supporting_facts(
                sample['context']['title'],
                sample['context']['sentences']
                )
            prediction = self.ask_model(
                sample["question"], supporting_facts
            )

            predictions[sample["id"]] = prediction
            correct_answers[sample["id"]] = sample['answer']

            print(
                f"[{i+1}/{sample_size}] "
                f"{sample['answer']} | "
                f"{prediction}"
            )

        score = 0
        for id in predictions:
            score += f1_score(
                predictions[id], correct_answers[id]
            )[0]
        print(f'Average F1 score: {score/sample_size}')

        # with open(OUTPUT_FOLDER / f'prompting_{dataset_split}_set.txt', 'w') as f:
        #     json.dump(predictions, f, indent=2)

if __name__ == '__main__':

    llm = LLMClient(**MODELS['groq'])
    p = PromptPipeline(llm_client=llm)
    p.run('validation', 10)