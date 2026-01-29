from flask import Flask, render_template, request
from recommender import recommend
import pandas as pd

app = Flask(__name__)

movies = pd.read_csv("movies.csv")["title"].tolist()

@app.route("/", methods=["GET", "POST"])
def index():
    selected = None
    recommendations = []

    if request.method == "POST":
        selected = request.form["movie"]
        recommendations = recommend(selected)

    return render_template(
        "index.html",
        movies=movies,
        selected=selected,
        recommendations=recommendations
    )

if __name__ == "__main__":
    app.run(debug=True)
