import os
import uuid
from flask import Flask, render_template, request
from blip_inference import generate_caption

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# create upload folder if not exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/", methods=["GET", "POST"])
def index():
    caption = None
    image_path = None

    if request.method == "POST":
        file = request.files["image"]
        if file:
        # generate unique filename
            ext = os.path.splitext(file.filename)[1]
            unique_name = f"{uuid.uuid4().hex}{ext}"

            image_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
            file.save(image_path)

            caption = generate_caption(image_path)

            print("MODEL OUTPUT:", caption)


    return render_template("index.html", caption=caption, image=image_path)

if __name__ == "__main__":
    app.run(debug=True)
