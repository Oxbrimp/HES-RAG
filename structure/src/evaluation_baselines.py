import argparse
import importlib
import json
import os 
import re 
import string
import time 


from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor


import matplotlib
matplotlib.use("Agg") # Better quality

import matplotlib.pyplot as plt
import numpy as np 
import pandas as pd 

SEED = 142 # Best seed to use (!)
RRF_C = 60
DEPTH  = 100

KS = (1,2,3,5,10,20,30,50)
METHODS = ("dense", "bm25", "hybrid")
LABELS = {
    "dense": "Dense (BGE + FAISS)",
    "bm25": "BM25",
    "hybrid": "Hybrid (RRF)"
}