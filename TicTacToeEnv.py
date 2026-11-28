class TicTacToeEnv:
    def __init__(self):
        # [["", "", ""], ["", "", ""], ["", "", ""]]
        self._state = [["" for _ in range(3)] for _ in range(3)]

    @property
    def state(self):
        return tuple([tuple(row) for row in self._state])

    def action(self, player, pos):
        row, col = pos
        try:
            if self._state[row][col] != "":
                print(f"Invalid Board Location: occupied ({row}, {col}).")
                return self.state, -10, True
            self._state[row][col] = player

        except IndexError:
            print(f"Invalid Board Location: out of range ({row}, {col}).")
            return self.state, -10, True

        state = self.state
        winner = self._evaluate_board_state()
        reward = 10 if winner == player else 0
        done = winner == player or (winner is None)

        if done:
            self.show()
            self.reset()
            print(("The winner is: " + player) if winner == player else "The game has resulted in a tie.")

        action_results = (state, reward, done)
        return action_results

    def _evaluate_board_state(self):
        inverted_board = [[], [], []]

        for row in self.state:
            for col in range(3):
                inverted_board[col].append(row[col])
            players = set(row)
            if len(players) == 1:
                winner = next(iter(players))
                if winner == "":
                    continue
                return winner

        for inverted_row in inverted_board:
            players = set(inverted_row)
            if len(players) == 1:
                winner = next(iter(players))
                if winner == "":
                    continue
                return winner

        diagonal_row = []
        inverted_diagonal_row = []
        for col, row in enumerate(self._state):
            diagonal_row.append(row[col])
            inverted_diagonal_row.append(row[2 - col])

        diagonal_board = [diagonal_row, inverted_diagonal_row]
        for row in diagonal_board:
            players = set(row)
            if len(players) == 1:
                winner = next(iter(players))
                if winner == "":
                    continue
                return winner

        tie = True
        for row in self.state:
            for col in row:
                if col == "":
                    tie = False
                    break
        if tie:
            return None

        return False

    def reset(self):
        self._state = [["" for _ in range(3)] for _ in range(3)]

    def show(self):
        print("____________________")
        for row in self._state:
            print(row)
