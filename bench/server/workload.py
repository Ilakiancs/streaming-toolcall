"""Synthetic copy workload: the model is asked to save a given text with write_file, so the tool call's length is set
by the text. Text is seeded word-list prose with numbered lines (keeps a small model on track); no real data."""
import random

ADJ = 'amber quiet narrow silver distant early gentle hollow bright patient restless tidy wooden broad'.split()
NOUN = 'river lantern harbor orchard ledger bridge meadow signal window garden engine archive valley market'.split()
VERB = 'crosses follows lights guards reaches records shelters joins opens circles feeds marks holds keeps'.split()
TOOLS = [{'type': 'function', 'function': {
    'name': 'write_file', 'description': 'Write text to a file, replacing it.',
    'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}, 'content': {'type': 'string'}},
                   'required': ['path', 'content']}}}]


def text(lines, seed):
    r = random.Random(seed)
    out = []
    for i in range(1, lines + 1):
        out.append(f'{i:04d}. The {r.choice(ADJ)} {r.choice(NOUN)} {r.choice(VERB)} the {r.choice(ADJ)} {r.choice(NOUN)}.')
    return '\n'.join(out)


def messages(lines, seed):
    return [{'role': 'user', 'content': 'Save the following text to doc.md with write_file, exactly as given, every line, '
             'unchanged. Do not reply with anything else.\n\n' + text(lines, seed)}]
