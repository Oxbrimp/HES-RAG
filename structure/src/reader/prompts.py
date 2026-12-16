import json
from .config import ASSISTANT_START

SYSTEM_ROLE = ("You are a multi-hop question answering system. Use only the numbered evidence\n"
               "provided. Reply with one JSON object and nothing else.")

# the adapter was trained on exactly this text: changing it means retraining
USER_TEMPLATE = """Evidence:
__EVIDENCE__

Question: __QUESTION__

Rules:
- Combine facts from different paragraphs when the question needs it.
- "answer": the shortest phrase that answers the question, such as a name, date,
  number or place. For yes/no questions use exactly "yes" or "no". Do not write a
  full sentence, repeat the question, or explain.
- "supporting_facts": the sentences needed to support the answer, as
  [paragraph, sentence] pairs like [[1, 0], [2, 3]]. Use only numbers shown above.
- If the evidence is not enough, still give your best guess for "answer".

Return exactly: {"answer": "...", "supporting_facts": [[p, s], ...]}"""

# Qwen3-4B-Instruct-2507 is non-thinking model, so 
# think block is removed and the reply starts directly with the JSON
EMPTY_THINK = "<think>\n\n</think>\n\n"


# builds paragraph context
# numbers paragraphs from 1 and sentences from 0
def write_evidence(paragraphs):
    evidence_lines = []
    for p_num, paragraph in enumerate(paragraphs, 1):
        evidence_lines.append(f"[{p_num}] {paragraph['title']}") 
        evidence_lines += [f"  [{p_num}.{s_num}] {sentence.strip()}" for s_num, sentence in enumerate(paragraph["sentences"])]
    return "\n".join(evidence_lines)


# System + user messages
def build_messages(row):
    user = (USER_TEMPLATE.replace("__EVIDENCE__", write_evidence(row["paragraphs"]))
            .replace("__QUESTION__", row["question"]))
    return [{"role": "system", "content": SYSTEM_ROLE}, {"role": "user", "content": user}]


# builds target JSON
# includes answer and supporting facts in format: 
# [paragraph number, sentence]
def build_target(row):
    pos = {paragraph["title"]: p_num for p_num, paragraph in enumerate(row["paragraphs"], 1)}
    sp = sorted([pos[t], s] for t, s in row["supporting_facts"])
    return json.dumps({"answer": row["answer"], "supporting_facts": sp}, ensure_ascii=False)


# builds full training text
# prompt + target reply (with the model's chat template)
def render_train(row, tokenizer):
    msgs = build_messages(row) + [{"role": "assistant", "content": build_target(row)}]
    text = tokenizer.apply_chat_template(msgs, tokenize=False)
    return text.replace(EMPTY_THINK, "")


# builds inference prompt: 
# system + user, ends with the assistant marker
def render_prompt(row, tokenizer):
    prompt = tokenizer.apply_chat_template(build_messages(row), tokenize=False, add_generation_prompt=True)
    assert prompt.endswith(ASSISTANT_START), "prompt should end with the assistant marker"
    return prompt
