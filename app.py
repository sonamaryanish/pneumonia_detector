from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os



import tensorflow as tf
import keras

print("TF:", tf.__version__)
print("Keras:", keras.__version__)


app = Flask(__name__)

#model = load_model("pneumonia_model.keras",compile=False,safe_mode=False,custom_objects={})

model = tf.keras.models.load_model(
    #"clean_model.keras",
    "pneumonia_model_2506.keras",
    compile=False,
    safe_mode=False,
    custom_objects={}
)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None

    if request.method == "POST":

        file = request.files["file"]

        if file:

            filepath = os.path.join(
                app.config["UPLOAD_FOLDER"],
                file.filename
            )

            file.save(filepath)

            img = image.load_img(
                filepath,
                target_size=(150, 150)
            )

            img_array = image.img_to_array(img)
            img_array = img_array / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            result = model.predict(img_array)

            if result[0][0] > 0.5:
                prediction = "Pneumonia"
            else:
                prediction = "Normal"

            return render_template(
                "index.html",
                prediction=prediction,
                image_path=filepath
            )

    return render_template("index.html")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)