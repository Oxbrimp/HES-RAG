"""
Answer and supporting-fact scoring, adapted from the official HotpotQA evaluation script
(hotpot_evaluate_v1.py): https://github.com/hotpotqa/hotpot
"""
import re
import string
from collections import Counter


# normalises an answer string before comparing
#   lowercase, no punctuation, no  articles, collapsed extra whitespace
def get_norm_answer(s):

    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


# finds word-overlap between predicted and ground truth answer
# returns (f1, precision, recall)
#   yes/no/noanswer must match exactly
def get_f1_score(prediction, truth):
    norm_pred = get_norm_answer(prediction)
    norm_truth = get_norm_answer(truth)

    if (norm_pred in ['yes','no','noanswer'] or norm_truth in ['yes','no','noanswer']) and norm_pred != norm_truth:
        return (0,0,0)

    pred_tokens = norm_pred.split()
    truth_tokens = norm_truth.split()
    common = Counter(pred_tokens) & Counter(truth_tokens)
    num_common = sum(common.values())

    if num_common == 0:
        return (0,0,0)
    
    precision = num_common / len(pred_tokens)
    recall = num_common / len(truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1, precision, recall


# 1 if the normalised answers are identical, else 0
def get_em_score(prediction, truth):
    return (get_norm_answer(prediction) == get_norm_answer(truth))


# supporting-fact EM and F1 for one question
#   fact is [title, sentence index] pair
#   converts predictions and gold to sets to ignore order
def get_sp_scores(prediction, gold):

    pred_facts = set(map(tuple, prediction))
    gold_facts = set(map(tuple, gold))

    correct = len(pred_facts & gold_facts)
    wrong = len(pred_facts - gold_facts)
    missed = len(gold_facts - pred_facts)

    if correct+wrong > 0: 
        precision = correct / (correct + wrong)
    else:
        precision = 0.0

    if correct+missed > 0: 
        recall = correct / (correct + missed)
    else: 
        recall= 0.0

    if precision+recall != 0:
        f1 = 2 * precision * recall / (precision + recall) 
    else:
        f1 = 0.0

    if wrong+missed ==0: 
        em = 1.0
    else:
        em = 0.0
    
    return em, f1
