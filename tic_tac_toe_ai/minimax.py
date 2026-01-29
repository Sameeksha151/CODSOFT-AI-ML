import math

HUMAN = "X"
AI = "O"

def check_winner(board):
    wins = [
        [0,1,2],[3,4,5],[6,7,8],
        [0,3,6],[1,4,7],[2,5,8],
        [0,4,8],[2,4,6]
    ]
    for a,b,c in wins:
        if board[a] == board[b] == board[c] and board[a] != "":
            return board[a]
    if "" not in board:
        return "draw"
    return None

def minimax(board, is_max):
    result = check_winner(board)
    if result == AI:
        return 1
    if result == HUMAN:
        return -1
    if result == "draw":
        return 0

    if is_max:
        best = -math.inf
        for i in range(9):
            if board[i] == "":
                board[i] = AI
                best = max(best, minimax(board, False))
                board[i] = ""
        return best
    else:
        best = math.inf
        for i in range(9):
            if board[i] == "":
                board[i] = HUMAN
                best = min(best, minimax(board, True))
                board[i] = ""
        return best

def best_move(board):
    best_score = -math.inf
    move = -1

    for i in range(9):
        if board[i] == "":
            board[i] = AI
            score = minimax(board, False)
            board[i] = ""
            if score > best_score:
                best_score = score
                move = i
    return move
