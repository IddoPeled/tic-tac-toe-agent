from TicTacToeEnv import TicTacToeEnv
import random

import os
import json
import ast

class Agent:
    def __init__(self, epsilon=0.2, gamma=0.9, alpha=0.1):
        self._q_table = JsonFileLogger("q_table")
        self.players = ["X", "O"]
        self.epsilon = epsilon  # exploration
        self.gamma = gamma  # discount factor
        self.alpha = alpha  # learning rate

    def play(self, player="X"):
        agent = self.players[1 - self.players.index(player) if player in self.players else 1]
        player = self.players[1 - self.players.index(agent)]
        q_table = self._q_table.read() or {}
        board = TicTacToeEnv()
        state = board.state

        if agent == self.players[0]:
            q_table_player_state = self._extract_actions(q_table, agent, state)
            action = max(q_table_player_state, key=lambda q_val: q_table_player_state.get(q_val))
            board.action(agent, action)

        done = False
        while not done:
            board.show()
            action = tuple([int(input(f"Enter {cord} location [0-2]: ")) for cord in ("row", "col")])
            state, _, done = board.action(player, action)
            if not done:
                q_table_player_state = self._extract_actions(q_table, agent, state)
                action = max(q_table_player_state, key=lambda q_val: q_table_player_state.get(q_val))
                state, _, done = board.action(agent, action)

    def train(self, episodes):
        board = TicTacToeEnv()
        q_table = self._q_table.read() or {}
        for episode in range(episodes):
            board.reset()

            player0, player0_state = self.players[0], board.state
            player0_action = self._choose_action(q_table, player0, player0_state)
            player0_expected = q_table[player0][player0_state][player0_action]
            player1_state, player0_reward, done = board.action(player0, player0_action)

            player1 = self.players[1]
            player1_action = self._choose_action(q_table, player1, player1_state)
            player1_expected = q_table[player1][player1_state][player1_action]
            player0_next_state, player1_reward, done = board.action(player1, player1_action)

            while not done:
                player0_actions = self._extract_actions(q_table, player0, player0_next_state)
                player0_observed = self.gamma * max(player0_actions.values())
                player0_q_value = self._calculate_q_value(player0_expected, player0_observed)
                q_table[player0][player0_state][player0_action] = player0_q_value

                player0_action = self._choose_action(q_table, player0, player0_next_state)
                player0_expected = q_table[player0][player0_next_state][player0_action]
                player1_next_state, player0_reward, done = board.action(player0, player0_action)
                player0_state = player0_next_state

                if not done:
                    player1_actions = self._extract_actions(q_table, player1, player1_next_state)
                    player1_observed = self.gamma * max(player1_actions.values())
                    player1_q_value = self._calculate_q_value(player1_expected, player1_observed)
                    q_table[player1][player1_state][player1_action] = player1_q_value

                    player1_action = self._choose_action(q_table, player1, player1_next_state)
                    player1_expected = q_table[player1][player1_next_state][player1_action]
                    player0_next_state, player1_reward, done = board.action(player1, player1_action)
                    player1_state = player1_next_state

            player0_observed = player0_reward
            player0_q_value = self._calculate_q_value(player0_expected, player0_observed)
            q_table[player0][player0_state][player0_action] = player0_q_value

            player1_observed = -player0_reward
            player1_q_value = self._calculate_q_value(player1_expected, player1_observed)
            q_table[player1][player1_state][player1_action] = player1_q_value
        self._q_table.write(q_table)

    @staticmethod
    def _extract_actions(q_table, p, s):
        if p not in q_table:
            q_table[p] = {}
        q_table_player = q_table[p]
        if s not in q_table_player:
            possible_actions = [(x, y) for x, row in enumerate(s) for y, cell in enumerate(row) if not cell]
            q_table_player[s] = {possible_action: 0 for possible_action in possible_actions}
        return q_table_player[s]

    def _choose_action(self, q_table,  player, state):
        q_table_player_state = self._extract_actions(q_table, player, state)
        if self.epsilon <= random.random():
            return max(q_table_player_state, key=lambda q_val: q_table_player_state.get(q_val))  # Goal policy
        else:
            return random.choice([_ for _ in q_table_player_state])  # Exploration policy

    def _calculate_q_value(self, expected, observed):
        return expected + self.alpha * (observed - expected)

class JsonFileLogger:
    def __init__(self, name):
        self.name = f"{name}.json"
        if not os.path.exists(self.name):
            with open(self.name, "w") as f:
                json.dump({}, f)

    def read(self):
        with open(self.name, "r") as f:
            return self._decode(json.load(f))

    def write(self, data):
        with open(self.name, "w") as f:
            json.dump(self._encode(data), f, indent=4)

    @staticmethod
    def _encode(q_table):
        out = {}
        for player, states in q_table.items():
            out[player] = {}
            for state, moves in states.items():
                state_str = str(state)
                out[player][state_str] = {str(a): v for a, v in moves.items()}
        return out

    @staticmethod
    def _decode(raw):
        out = {}
        for player, states in raw.items():
            p_states = {}
            for state_str, moves in states.items():
                state = ast.literal_eval(state_str)
                p_states[state] = {ast.literal_eval(a): v for a, v in moves.items()}
            out[player] = p_states
        return out
