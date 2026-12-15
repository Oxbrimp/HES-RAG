from collections import Counter, defaultdict
import re
import string

def process_supporting_facts(titles, sentences):

    supporting_facts = {}

    for i, title in enumerate(titles):
        supporting_facts[title] = ""

        for s in sentences[i]:
            supporting_facts[title] += s

    return supporting_facts

def get_supporting_facts(supporting_indices, context):
    """
    Return the actual sentences of supporting facts from the context,
    using the `supporting_facts` indicies.
    """

    processed_context = dict(zip(
        context['title'],
        context['sentences']
    ))

    supporting_titles =  supporting_indices['title']
    supporting_sent_id = supporting_indices['sent_id']

    relevant_context = defaultdict(str)
    for title, sent_id in zip(supporting_titles, supporting_sent_id):
        relevant_context[title] += processed_context[title][sent_id]

    return dict(relevant_context)

# -------------------- Functions taken from hotpotqa/hotpot/hotpot_evaluate_v1.py repo --------------------
def normalize_answer(s):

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


def f1_score(prediction, ground_truth):
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)

    ZERO_METRIC = (0, 0, 0)

    if normalized_prediction in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
        return ZERO_METRIC
    if normalized_ground_truth in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
        return ZERO_METRIC

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return ZERO_METRIC
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1, precision, recall

def exact_match_score(prediction, ground_truth):
    return (normalize_answer(prediction) == normalize_answer(ground_truth))
# -------------------- Functions taken from hotpotqa/hotpot/hotpot_evaluate_v1.py repo --------------------
