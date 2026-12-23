import random
import time

EMPTY = " "
WIN_SCORE = 1_000_000


class Board:
    def __init__(self, size=3):
        self.size = size
        self.need = 3 if size == 3 else 4          # marks in a row needed to win
        self.cells = [EMPTY] * (size * size)
        self.history = []
        self.lines = self._build_lines()
        self.lines_through = [[l for l in self.lines if i in l] for i in range(size * size)]

    def _build_lines(self):
        """Every possible winning line, computed once."""
        lines = []
        for r in range(self.size):
            for c in range(self.size):
                for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                    end_r = r + dr * (self.need - 1)
                    end_c = c + dc * (self.need - 1)
                    if 0 <= end_r < self.size and 0 <= end_c < self.size:
                        lines.append(tuple((r + dr * k) * self.size + c + dc * k
                                           for k in range(self.need)))
        return lines

    def moves(self):
        return [i for i, v in enumerate(self.cells) if v == EMPTY]

    def play(self, i, mark):
        self.cells[i] = mark
        self.history.append(i)

    def undo(self):
        self.cells[self.history.pop()] = EMPTY

    def winner_at(self, i):
        """Winning line through cell i, or None. Only checks lines that changed."""
        mark = self.cells[i]
        for line in self.lines_through[i]:
            if all(self.cells[j] == mark for j in line):
                return line
        return None

    def full(self):
        return EMPTY not in self.cells

    def show(self, highlight=()):
        width = len(str(self.size * self.size))
        print()
        for r in range(self.size):
            row = []
            for c in range(self.size):
                i = r * self.size + c
                v = self.cells[i]
                text = str(i + 1) if v == EMPTY else v
                if i in highlight:
                    text = f"*{v}"
                row.append(text.center(width + 2))
            print("|".join(row))
            if r < self.size - 1:
                print("+".join(["-" * (width + 2)] * self.size))
        print()


class TimeUp(Exception):
    pass


class AI:
    """Negamax search with alpha-beta pruning, iterative deepening and a cache."""

    LEVELS = {"easy": (1, 0.2), "medium": (3, 1.0), "hard": (25, 3.0)}  # depth, seconds

    def __init__(self, mark, level="hard"):
        self.mark = mark
        self.level = level
        self.max_depth, self.time_limit = self.LEVELS[level]

    def choose(self, board):
        moves = self._ordered(board)
        if self.level == "easy" and random.random() < 0.6:
            return random.choice(moves)

        self.deadline = time.monotonic() + self.time_limit
        self.cache = {}
        best = moves[0]
        start_len = len(board.history)
        try:
            for depth in range(1, min(self.max_depth, len(moves)) + 1):
                score, move = self._root(board, moves, depth)
                best = move
                moves.remove(move)
                moves.insert(0, move)              # search the best move first next time
                if abs(score) >= WIN_SCORE - 100:  # forced result found
                    break
        except TimeUp:
            while len(board.history) > start_len:  # restore the board
                board.undo()
        return best

    def _root(self, board, moves, depth):
        alpha, best = -WIN_SCORE * 2, moves[0]
        for m in moves:
            score = self._try(board, m, self.mark, depth, alpha, WIN_SCORE * 2, 0)
            if score > alpha:
                alpha, best = score, m
        return alpha, best

    def _try(self, board, move, mark, depth, alpha, beta, ply):
        """Score of playing `move`, from the point of view of `mark`."""
        board.play(move, mark)
        if board.winner_at(move):
            score = WIN_SCORE - ply                # prefer quicker wins
        elif board.full():
            score = 0
        else:
            other = "O" if mark == "X" else "X"
            score = -self._search(board, other, depth - 1, -beta, -alpha, ply + 1)
        board.undo()
        return score

    def _search(self, board, mark, depth, alpha, beta, ply):
        if time.monotonic() > self.deadline:
            raise TimeUp
        if depth == 0:
            return self._evaluate(board, mark)

        key = ("".join(board.cells), mark, depth)
        if key in self.cache:
            flag, value = self.cache[key]
            if flag == "exact" or (flag == "low" and value >= beta) or (flag == "high" and value <= alpha):
                return value

        start_alpha, best = alpha, -WIN_SCORE * 2
        for m in self._ordered(board):
            best = max(best, self._try(board, m, mark, depth, alpha, beta, ply))
            alpha = max(alpha, best)
            if alpha >= beta:
                break

        flag = "high" if best <= start_alpha else "low" if best >= beta else "exact"
        self.cache[key] = (flag, best)
        return best

    def _ordered(self, board):
        """Cells on more lines (the centre) first, which makes pruning faster."""
        moves = board.moves()
        random.shuffle(moves)                      # vary play between equal moves
        moves.sort(key=lambda i: len(board.lines_through[i]), reverse=True)
        return moves

    def _evaluate(self, board, mark):
        """Heuristic: reward lines that only one side can still complete."""
        score = 0
        for line in board.lines:
            values = [board.cells[i] for i in line]
            filled = len(values) - values.count(EMPTY)
            if filled == 0:
                continue
            mine = values.count(mark)
            if mine == filled:
                score += 10 ** mine
            elif mine == 0:
                score -= 10 ** filled
        return score


def ask(prompt, options):
    while True:
        answer = input(prompt).strip().lower()
        if answer in options:
            return answer
        print("Please type one of:", ", ".join(options))


def play_round(size, players, first):
    """players maps mark -> AI object, or None for a human. Returns 'X', 'O', 'draw' or 'quit'."""
    board = Board(size)
    turn = first
    print(f"\nGet {board.need} in a row to win.")
    while True:
        ai = players[turn]
        if ai:
            print(f"Computer ({turn}) is thinking...")
            move = ai.choose(board)
            print(f"Computer plays {move + 1}")
        else:
            board.show()
            command = input(f"{turn}, pick a cell (u = undo, h = hint, q = quit): ").strip().lower()
            if command == "q":
                return "quit"
            if command == "h":
                print("Hint: try cell", AI(turn, "medium").choose(board) + 1)
                continue
            if command == "u":
                # Against the computer, take back its move and yours.
                steps = 2 if any(players.values()) else 1
                if len(board.history) < steps:
                    print("Nothing to undo.")
                    continue
                for _ in range(steps):
                    board.undo()
                if steps == 1:
                    turn = "O" if turn == "X" else "X"
                continue
            if not command.isdecimal() or int(command) - 1 not in board.moves():
                print("Invalid move, choose a free number.")
                continue
            move = int(command) - 1

        board.play(move, turn)
        line = board.winner_at(move)
        if line:
            board.show(highlight=line)
            print(f"{turn} wins!")
            return turn
        if board.full():
            board.show()
            print("It's a draw.")
            return "draw"
        turn = "O" if turn == "X" else "X"


def main():
    print("=== ADVANCED TIC TAC TOE ===")
    size = int(ask("Board size (3, 4, 5): ", ["3", "4", "5"]))
    mode = ask("Mode: 1) vs computer  2) two players : ", ["1", "2"])

    players = {"X": None, "O": None}
    if mode == "1":
        level = ask("Difficulty (easy/medium/hard): ", list(AI.LEVELS))
        human = ask("Play as X or O? ", ["x", "o"]).upper()
        other = "O" if human == "X" else "X"
        players[other] = AI(other, level)

    scores = {"X": 0, "O": 0, "draw": 0}
    first = "X"
    while True:
        result = play_round(size, players, first)
        if result == "quit":
            break
        scores[result] += 1
        print(f"Score -> X: {scores['X']}  O: {scores['O']}  Draws: {scores['draw']}")
        if ask("Play again? (y/n): ", ["y", "n"]) == "n":
            break
        first = "O" if first == "X" else "X"        # alternate who starts
    print("Thanks for playing!")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye!")