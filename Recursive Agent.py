from TicTacToeEnv import TicTacToeEnv
import random

class Agent:
    def __init__(self, epsilon=0.2, gamma=0.9, alpha=0.1, episodes=1000):
        self._q_table = {}
        self.board = TicTacToeEnv()
        self.players = ["X", "O"]

        self.epsilon = epsilon  # exploration
        self.gamma = gamma  # discount factor
        self.alpha = alpha  # learning rate
        self.episodes = episodes

    def train(self):
        self.board.reset()
        for episode in range(self.episodes):
            self._action(self.board.state)

    def _action(self, former_state, former_action=None, move_count=0):
        state, player = self.board.state, self.players[move_count % 2]
        move_count += 1

        q_table_player_state = self._extract_actions(player, state)

        if self.epsilon <= random.random():
            action = max(q_table_player_state, key=lambda q_val: q_table_player_state.get(q_val))  # Goal policy
        else:
            action = random.choice([_ for _ in q_table_player_state])  # Exploration policy

        reward, done = self.board.action(player, action)
        former_player = self.players[move_count % 2]

        expected_q_value = self._q_table[former_player][former_state][former_action] if former_action else 0

        bootstrap = 0
        if not done:
            future_state, reward = self._action(state, action, move_count)
            bootstrap = self.gamma * max(self._extract_actions(former_player, future_state).values())
        observed_q_value = reward + bootstrap
        td_error = observed_q_value - expected_q_value
        q_value = expected_q_value + self.alpha * td_error

        if former_action:
            self._q_table[former_player][former_state][former_action] = q_value
        return state, -reward if done else 0

    def _extract_actions(self, p, s):
        if not self._q_table.get(p):
            self._q_table[p] = {}
        q_table_player = self._q_table[p]
        if not q_table_player.get(s):
            possible_actions = [(x, y) for x, row in enumerate(s) for y, cell in enumerate(row) if not cell]
            q_table_player[s] = {possible_action: 0 for possible_action in possible_actions}
        return q_table_player[s]
