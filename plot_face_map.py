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

    # Add celeb faces with unique image for each encoding
    for celeb, enc_list in celeb_encodings.items():
        celeb_folder = os.path.join("celebs", celeb)
        img_files = [f for f in os.listdir(celeb_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        img_paths = [os.path.join(celeb_folder, f) for f in img_files]

        for i, (enc, img_path) in enumerate(zip(enc_list, img_paths)):
            encodings.append(enc)
            img = Image.open(img_path).convert("RGB")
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

    # Normalize TSNE output to [0, 1] for better plotting
    x_min, x_max = reduced.min(0), reduced.max(0)
    reduced = (reduced - x_min) / (x_max - x_min)

    plt.figure(figsize=(6, 6), dpi=100)
    ax = plt.gca()
    plt.title("Face Similarity Map (similar faces are positioned closer)", fontsize=10)

    for (x, y), img, label in zip(reduced, images, labels):
        thumb = img.copy()
        thumb.thumbnail((40, 40))  # slightly larger now
        ax.imshow(thumb, extent=(x, x + 0.05, y, y + 0.05))
        ax.text(x, y, label, fontsize=5)


    plt.axis("off")
    plt.savefig(output_file, bbox_inches="tight")
    plt.close()
    print(f"✅ Map saved as: {output_file}")

if __name__ == "__main__":
    encs, imgs, labels = load_all_encodings()
    plot_faces_tsne(encs, imgs, labels)
