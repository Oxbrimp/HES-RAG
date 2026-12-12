# Initial Structure - Branch 
* Improving Multi-Hop Open QA using Hybrid Retreival & Supervised Fine-Tuning of LLMs

- RAG (Retrieval-Augmented Generation) is the starting baseline of comparison to the hybrid model. The Wikipedia Corpus provided by HotSpotQA is used.

- Investigation entails if combining hybrid document retrieval with domain-adapted LLM fine-tuning improves the reliability (and accuracy) of multi-hop question answering

**For Testing : Please use random seed 142 for reproducibility**

**Calling Entry Point Main.py**
* (ie): For a training loop using the pipeline, and a 'RAG' system
```
python3 main.py --training -p "rag"
```


**Before Running the hybrid / rag pipeline(s)**
```
export MISTRAL_API_KEY="[YOUR_KEY_ID_HERE_PLEASE]"
```
*Alternatively on Windows*
```
$env:MISTRAL_API_KEY = "[YOUR_KEY_ID_HERE_PLEASE]"
```
*Ensuring your in your virtual environment for both(!)*

**Entering Virtual Environment**
```
source env/bin/activate
```
alterantively for windows
```
env\Scripts\activate.bat
```


**To Run Evaluations to obtain metrics**
```
python .\structure\src\evaluation_baselines.py --rag-module .\structure\src\rag_pipeline.py --holdout 50 --out results_smoke
```


**Requirements**
* Pyplot
* Matplotlib
* Spacy
* PyTorch ( 3.0v ) 