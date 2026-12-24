from rlcard.envs.limitholdem import LimitholdemEnv


CALL, RAISE, FOLD, CHECK = range(4)


class HeadsUpLimitHoldem(LimitholdemEnv):
    """RLCard 1.2.0 with heads-up turn order and clean initial observations."""

    def __init__(self, seed):
        super().__init__({"game_num_players": 2, "allow_step_back": False, "seed": seed})

    def reset(self):
        # RLCard builds the initial observation before clearing the raise counts.
        self.game.history_raise_nums = [0, 0, 0, 0]
        state, first_player = super().reset()
        self.big_blind_player = 1 - first_player
        return state, first_player

    def step(self, action, raw_action=False):
        legal_actions = self.game.get_legal_actions()
        if not raw_action:
            legal_actions = {self.actions.index(name) for name in legal_actions}
        if action not in legal_actions:
            raise ValueError(f"Illegal action {action!r}. Legal actions: {legal_actions}")

        previous_round = self.game.round_counter
        state, player = super().step(action, raw_action=raw_action)
        if self.game.round_counter != previous_round and not self.is_over():
            # The big blind acts first on the flop, turn and river in heads-up play.
            player = self.big_blind_player
            self.game.game_pointer = player
            self.game.round.game_pointer = player
            state = self.get_state(player)
        return state, player
