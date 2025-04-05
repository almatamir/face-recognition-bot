import os
import numpy as np
import face_recognition
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from PIL import Image
from telegram_bot import (
    known_face_encodings, known_face_names,
    celeb_encodings, celeb_images, load_celeb_encodings
)

load_celeb_encodings()  # <--- Force-load celebrity encodings

def load_all_encodings():
    encodings = []
    images = []
    labels = []

    # Add user-known faces (using placeholder image)
    for name, encoding in zip(known_face_names, known_face_encodings):
        encodings.append(encoding)
        placeholder = Image.new("RGB", (20, 20), color=(100, 150, 200))
        images.append(placeholder)
        labels.append(name)

    # Add celeb faces
    for celeb, enc_list in celeb_encodings.items():
        for i, enc in enumerate(enc_list):
            encodings.append(enc)
            img_path = celeb_images[celeb]
            img = Image.open(img_path)
            img = img.convert("RGB")  # Ensure consistency
            images.append(img)
            labels.append(f"{celeb}{i+1}")

    print(f"✅ Loaded {len(encodings)} total face encodings")
    return np.array(encodings), images, labels

def plot_faces_tsne(encodings, images, labels, output_file="map.png"):
    if len(encodings) < 3:
        print(f"❗ Not enough encodings to plot a map (need at least 3, got {len(encodings)})")
        return

    perplexity = min(30, len(encodings) - 1)
    print(f"📊 Using perplexity = {perplexity}, for {len(encodings)} samples")
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42)
    reduced = tsne.fit_transform(encodings)

    plt.figure(figsize=(6, 6), dpi=100)
    ax = plt.gca()
    plt.title("Face Similarity Map (similar faces are positioned closer)", fontsize=10)

    for (x, y), img, label in zip(reduced, images, labels):
        thumb = img.copy()
        thumb.thumbnail((20, 20))
        ax.imshow(thumb, extent=(x, x+0.4, y, y+0.4))
        ax.text(x, y, label, fontsize=5)

    plt.axis("off")
    plt.savefig(output_file, bbox_inches="tight")
    plt.close()
    print(f"✅ Map saved as: {output_file}")

if __name__ == "__main__":
    encs, imgs, labels = load_all_encodings()
    plot_faces_tsne(encs, imgs, labels)
