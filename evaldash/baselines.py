"""Strategies that need no model, so a number has a floor under it.

A score on its own says nothing: 5% could be a model doing real work badly or a
model doing nothing at all. These strategies answer every question with a fixed
rule, cost nothing to run, and put a line under the model's score. If a model
does not beat them, the model is not doing the task.
"""
import re

NUMBER = re.compile(r'-?\d[\d,]*\.?\d*')


def zero(_prompt):
    """The smallest possible answer: always say zero, in the requested format."""
    return 'Answer: 0'


def last_number(prompt):
    """Copy the last number that appears in the question.

    Many word problems mention the answer's number somewhere in the setup, and
    a model that has learned nothing about arithmetic can still win an item by
    echoing a number back.
    """
    found = NUMBER.findall(prompt)
    if not found:
        return 'Answer: 0'
    return 'Answer: %s' % found[-1].replace(',', '')


def first_choice(_prompt):
    """Pick option A every time. On a four-option question that is a 25% chance
    floor, which is what a model has to beat for its score to mean anything."""
    return 'Answer: A'


STRATEGIES = {'zero': zero, 'last-number': last_number, 'first-choice': first_choice}


def get(name):
    """Return (generate, settings) for a baseline name such as 'zero'."""
    try:
        generate = STRATEGIES[name]
    except KeyError:
        raise ValueError('unknown baseline %r; choose from %s'
                         % (name, ', '.join(sorted(STRATEGIES)))) from None
    return generate, {'backend': 'baseline', 'strategy': name, 'decoding': 'none',
                      'device': 'cpu', 'mean_seconds_per_item': 0.0}
