import string

def clean_caption(caption):
    caption = caption.lower()
    caption = caption.translate(str.maketrans('', '', string.punctuation))
    words = caption.split()
    words = [word for word in words if word.isalpha() and len(word) > 1]
    caption = ' '.join(words)
    caption = 'startseq ' + caption + ' endseq'
    return caption


def load_and_clean_captions(filename):
    captions_dict = {}

    with open(filename, 'r', encoding='utf-8') as file:
        for line in file:
            line = line.strip()
            if len(line) == 0:
                continue

            parts = line.split(',', 1)
            if len(parts) < 2:
                continue

            image_part, caption = parts
            image_id = image_part.split('.')[0]

            cleaned_caption = clean_caption(caption)

            if image_id not in captions_dict:
                captions_dict[image_id] = []

            captions_dict[image_id].append(cleaned_caption)

    return captions_dict


if __name__ == "__main__":
    captions = load_and_clean_captions("dataset/captions.txt")
    print("Total images:", len(captions))

    for key in list(captions.keys())[:1]:
        print("Image ID:", key)
        for cap in captions[key]:
            print(cap)
