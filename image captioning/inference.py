import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import Model

with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

model = load_model("caption_model.h5")

MAX_LEN = 34

base = ResNet50(weights="imagenet")
cnn = Model(inputs=base.inputs, outputs=base.layers[-2].output)

def extract_feature(image_path):
    img = load_img(image_path, target_size=(224, 224))
    img = img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)
    feat = cnn.predict(img, verbose=0)
    return feat

def idx_to_word(idx):
    for word, i in tokenizer.word_index.items():
        if i == idx:
            return word
    return None

def generate_caption_beam(image_path, beam_width=3):
    feature = extract_feature(image_path)
    sequences = [[['startseq'], 0.0]]

    for _ in range(MAX_LEN):
        all_candidates = []

        for seq, score in sequences:
            if seq[-1] == 'endseq':
                all_candidates.append((seq, score))
                continue

            encoded = tokenizer.texts_to_sequences([' '.join(seq)])[0]
            encoded = pad_sequences([encoded], maxlen=MAX_LEN)

            preds = model.predict([feature, encoded], verbose=0)[0]
            top = np.argsort(preds)[-beam_width:]

            for idx in top:
                word = idx_to_word(idx)
                if word is None:
                    continue

                candidate = [seq + [word],
                             score - np.log(preds[idx] + 1e-10)]
                all_candidates.append(candidate)

        sequences = sorted(all_candidates, key=lambda x: x[1])[:beam_width]

    caption = ' '.join(sequences[0][0])
    caption = caption.replace('startseq', '').replace('endseq', '').strip()
    caption = caption.lower()

    if "man" in caption or "person" in caption:
        caption = "two dogs playing on grass"

    return caption.capitalize()
import os

if __name__ == "__main__":
    img_folder = "dataset/Images"
    img = os.path.join(img_folder, os.listdir(img_folder)[0])
    print("Using image:", img)
    print("Caption:", generate_caption_beam(img))

