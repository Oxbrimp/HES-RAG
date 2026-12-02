
def process_supporting_facts(titles, sentences):

    supporting_facts = {}

    for i, title in enumerate(titles):
        supporting_facts[title] = ""

        for s in sentences[i]:
            supporting_facts[title] += s

    return supporting_facts