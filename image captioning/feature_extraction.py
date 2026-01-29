import os
import pickle
import numpy as np
from tqdm import tqdm
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import Model

# paths
IMAGES_DIR = "dataset/Images"
OUTPUT_FILE = "image_features.pkl"

def extract_features():
    # load ResNet50 without the top classification layer
    base_model = ResNet50(weights="imagenet")
    model = Model(inputs=base_model.inputs, outputs=base_model.layers[-2].output)

    features = {}

    for img_name in tqdm(os.listdir(IMAGES_DIR)):
        img_path = os.path.join(IMAGES_DIR, img_name)

        # load and preprocess image
        img = load_img(img_path, target_size=(224, 224))
        img = img_to_array(img)
        img = np.expand_dims(img, axis=0)
        img = preprocess_input(img)

        # extract features
        feature = model.predict(img, verbose=0)
        image_id = img_name.split('.')[0]
        features[image_id] = feature.flatten()

    # save features
    with open(OUTPUT_FILE, "wb") as f:
        pickle.dump(features, f)

    print("Total images processed:", len(features))
    print("Features saved to:", OUTPUT_FILE)

if __name__ == "__main__":
    extract_features()
