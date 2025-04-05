import os
import numpy as np
import face_recognition
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_distances
from PIL import Image
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

# Import face encodings from telegram_bot
from telegram_bot import (
    known_face_encodings, known_face_names,
    celeb_encodings, celeb_images, load_celeb_encodings
)

def crop_face(image, encoding):
    face_locations = face_recognition.face_locations(np.array(image))
    face_encodings = face_recognition.face_encodings(np.array(image), face_locations)

    for (top, right, bottom, left), enc in zip(face_locations, face_encodings):
        if np.linalg.norm(enc - encoding) < 0.6:
            return image.crop((left, top, right, bottom))
    return image

def load_all_encodings():
    encodings = []
    images = []
    labels = []

    load_celeb_encodings()

    print("Loading known face encodings...")
    for name, encoding in zip(known_face_names, known_face_encodings):
        encodings.append(encoding)
        placeholder = Image.new("RGB", (40, 40), color=(100, 150, 200))
        images.append(placeholder)
        labels.append(name)

    print("Loading celebrity face encodings...")
    for celeb, enc_list in celeb_encodings.items():
        celeb_folder = os.path.join("celebs", celeb)
        if not os.path.exists(celeb_folder):
            print(f"Warning: Celebrity folder {celeb_folder} does not exist")
            continue

        img_files = [f for f in os.listdir(celeb_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        img_paths = [os.path.join(celeb_folder, f) for f in img_files]

        num_to_use = min(len(enc_list), len(img_paths))

        for i in range(num_to_use):
            try:
                encoding = enc_list[i]
                encodings.append(encoding)
                img = Image.open(img_paths[i]).convert("RGB")
                face_img = crop_face(img, encoding)
                face_img = face_img.resize((40, 40), Image.LANCZOS)
                images.append(face_img)
                labels.append(f"{celeb}{i+1}")
            except Exception as e:
                print(f"Error loading {img_paths[i] if i < len(img_paths) else 'unknown'}: {e}")

    print(f"✅ Loaded {len(encodings)} total face encodings")
    return np.array(encodings), images, labels

def calculate_clusters(encodings, n_clusters=None):
    if n_clusters is None:
        n_clusters = max(3, min(len(encodings) // 3, 10))
    clustering = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward')
    return clustering.fit_predict(encodings)

def distribute_points(tsne_result, clusters, min_distance=0.05, max_iterations=20):
    positions = tsne_result.copy()
    n_points = positions.shape[0]

    for _ in range(max_iterations):
        moved = False
        for i in range(n_points):
            for j in range(i + 1, n_points):
                diff = positions[i] - positions[j]
                dist = np.linalg.norm(diff)
                if clusters[i] == clusters[j]:
                    local_min_dist = min_distance * 0.7
                else:
                    local_min_dist = min_distance
                if dist < local_min_dist:
                    if dist == 0:
                        direction = np.random.rand(2)
                    else:
                        direction = diff / dist
                    shift = (local_min_dist - dist) * 0.2
                    positions[i] += direction * shift
                    positions[j] -= direction * shift
                    moved = True
        positions = np.clip(positions, 0.01, 0.99)
        if not moved:
            break

    return positions

def plot_faces_tsne(encodings, images, labels, output_file="map.png"):
    if len(encodings) < 3:
        print(f"❗ Not enough encodings to plot a map (need at least 3, got {len(encodings)})")
        return

    clusters = calculate_clusters(encodings)
    print(f"🔍 Identified {len(np.unique(clusters))} face similarity clusters")

    perplexity = min(30, len(encodings) - 1)
    print(f"📊 Using perplexity = {perplexity}, for {len(encodings)} samples")

    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        early_exaggeration=30,
        learning_rate=200,
        max_iter=2000,
        random_state=42,
        init='random'
    )

    similarities = 1 - cosine_distances(encodings)
    enhanced_encodings = encodings * (np.power(similarities, 5).mean(axis=1)[:, np.newaxis] + 0.1)

    reduced = tsne.fit_transform(enhanced_encodings)
    x_min, x_max = reduced.min(0), reduced.max(0)
    reduced = (reduced - x_min) / (x_max - x_min)

    for cluster_id in np.unique(clusters):
        cluster_points = reduced[clusters == cluster_id]
        if len(cluster_points) > 1:
            centroid = np.mean(cluster_points, axis=0)
            for i, idx in enumerate(np.where(clusters == cluster_id)[0]):
                reduced[idx] = reduced[idx] * 0.6 + centroid * 0.4

    distributed = distribute_points(reduced, clusters, min_distance=0.08, max_iterations=15)

    plt.figure(figsize=(15, 15), dpi=150, facecolor='white')
    ax = plt.gca()
    ax.set_axis_off()

    box_size = 0.04
    label_box_height = 0.02
    gap = 0.001

    fig = plt.gcf()

    for i, ((x, y), img, label) in enumerate(zip(distributed, images, labels)):
        img_array = np.array(img)
        image_ax = fig.add_axes([x, y, box_size, box_size], anchor='NW')
        image_ax.imshow(img_array)
        image_ax.axis('off')

        label_ax = fig.add_axes([x, y - label_box_height - gap, box_size, label_box_height], anchor='NW')
        label_ax.text(0.5, 0.5, label, ha='center', va='center', fontsize=7, bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.2'))
        label_ax.axis('off')
        label_ax.set_facecolor('white')

    plt.text(0.0, 1.02, "Face Similarity Map (similar faces are positioned closer)", fontsize=14, ha='left', transform=plt.gcf().transFigure)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(output_file, bbox_inches="tight", dpi=200, facecolor='white')
    plt.close()
    print(f"✅ Map saved as: {output_file}")

def main():
    print("Starting face similarity mapping...")
    try:
        encs, imgs, labels = load_all_encodings()
        if len(encs) > 0:
            plot_faces_tsne(encs, imgs, labels)
        else:
            print("❌ No face encodings were loaded. Check your data sources.")
    except Exception as e:
        print(f"❌ Error generating face similarity map: {e}")

if __name__ == "__main__":
    main()
