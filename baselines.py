from random import Random

from poker_env import CALL, CHECK, FOLD, RAISE


ACTION_PRIORITIES = {
    "check_call": (CHECK, CALL, FOLD),
    "raise_first": (RAISE, CHECK, CALL, FOLD),
}
BASELINES = ("random", *ACTION_PRIORITIES)


class BaselineAgent:
    use_raw = False

    def __init__(self, name, seed):
        self.priority = () if name == "random" else ACTION_PRIORITIES[name]
        self.random = Random(seed)

    def step(self, state):
        legal_actions = state["legal_actions"]
        if self.priority:
            return next(action for action in self.priority if action in legal_actions)
        return self.random.choice(tuple(legal_actions))

    def eval_step(self, state):
        return self.step(state), {}
