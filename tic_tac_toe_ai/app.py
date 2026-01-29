from flask import Flask, render_template, request
from minimax import best_move, check_winner

app = Flask(__name__)
board = [""] * 9

@app.route("/", methods=["GET", "POST"])
def index():
    global board
    winner = None

    if request.method == "POST":
        if "reset" in request.form:
            board = [""] * 9
        else:
            pos = int(request.form["pos"])
            if board[pos] == "":
                board[pos] = "X"

                if not check_winner(board):
                    ai_pos = best_move(board)
                    if ai_pos != -1:
                        board[ai_pos] = "O"

        winner = check_winner(board)

    return render_template("index.html", board=board, winner=winner)

if __name__ == "__main__":
    app.run(debug=True)
