import os
import numpy as np
import face_recognition
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_distances
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend

def crop_face(image, encoding):
    face_locations = face_recognition.face_locations(np.array(image))
    face_encodings = face_recognition.face_encodings(np.array(image), face_locations)

    for (top, right, bottom, left), enc in zip(face_locations, face_encodings):
        if np.linalg.norm(enc - encoding) < 0.6:
            return image.crop((left, top, right, bottom))
    return image
def load_user_uploaded_faces():
    encodings = []
    images = []
    labels = []

    path_file = "temp/image_paths.txt"
    if not os.path.exists(path_file):
        print("❌ No image_paths.txt found.")
        return [], [], []

    with open(path_file, "r") as f:
        lines = [line.strip() for line in f if "|" in line]

    for line in lines:
        try:
            name, img_path = line.split("|")
            image = face_recognition.load_image_file(img_path)
            face_encs = face_recognition.face_encodings(image)

            if not face_encs:
                print(f"⚠️ No faces found in {img_path}")
                continue

            for j, enc in enumerate(face_encs):
                encodings.append(enc)
                pil_img = Image.open(img_path).convert("RGB")
                face_img = crop_face(pil_img, enc).resize((40, 40), Image.LANCZOS)
                images.append(face_img)
                labels.append(name)
        except Exception as e:
            print(f"❌ Error processing {line}: {e}")

    print(f"✅ Loaded {len(encodings)} face(s) with names.")
    return np.array(encodings), images, labels

def calculate_clusters(encodings, n_clusters=None):
    if n_clusters is None:
        n_clusters = max(2, min(len(encodings) // 2, 8))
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
                    direction = diff / dist if dist != 0 else np.random.rand(2)
                    shift = (local_min_dist - dist) * 0.2
                    positions[i] += direction * shift
                    positions[j] -= direction * shift
                    moved = True
        positions = np.clip(positions, 0.01, 0.99)
        if not moved:
            break
    return positions

def plot_faces_tsne(encodings, images, labels, output_file="map.png"):
    if len(encodings) < 2:
        print(f"❗ Need at least 2 faces to generate map (got {len(encodings)}).")
        return

    clusters = calculate_clusters(encodings)
    print(f"🔍 Clusters found: {len(np.unique(clusters))}")

    tsne = TSNE(n_components=2, perplexity=min(30, len(encodings) - 1), random_state=42, init='random', learning_rate=200, max_iter=2000)
    similarities = 1 - cosine_distances(encodings)

    # Make similar faces way more influential
    enhanced_encodings = encodings * (np.power(similarities, 12).mean(axis=1)[:, np.newaxis] + 0.1)

    reduced = tsne.fit_transform(enhanced_encodings)
    x_min, x_max = reduced.min(0), reduced.max(0)
    reduced = (reduced - x_min) / (x_max - x_min)

    # Strong cluster pull
    for cluster_id in np.unique(clusters):
        cluster_points = reduced[clusters == cluster_id]
        if len(cluster_points) > 1:
            centroid = np.mean(cluster_points, axis=0)
            for idx in np.where(clusters == cluster_id)[0]:
                reduced[idx] = reduced[idx] * 0.3 + centroid * 0.7
        reduced[idx] = reduced[idx] * 0.3 + centroid * 0.7  # Pull more strongly to cluster center

    distributed = distribute_points(reduced, clusters)

    plt.figure(figsize=(12, 12), dpi=150)
    fig = plt.gcf()
    ax = plt.gca()
    ax.set_axis_off()

    box_size = 0.05
    label_box_height = 0.02
    gap = 0.001

    for (x, y), img, label in zip(distributed, images, labels):
        img_array = np.array(img)
        image_ax = fig.add_axes([x, y, box_size, box_size], anchor='NW')
        image_ax.imshow(img_array)
        image_ax.axis('off')

        label_ax = fig.add_axes([x, y - label_box_height - gap, box_size, label_box_height], anchor='NW')
        label_ax.text(0.5, 0.5, label, ha='center', va='center', fontsize=6,
                      bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.2'))
        label_ax.axis('off')

    plt.tight_layout()
    plt.savefig(output_file, bbox_inches='tight')
    plt.close()
    print(f"✅ Map saved to: {output_file}")

def main():
    print("🧠 Generating face map from user-uploaded images...")
    encs, imgs, labels = load_user_uploaded_faces()
    if len(encs) > 1:
        plot_faces_tsne(encs, imgs, labels)
    else:
        print("❌ Not enough faces to generate a map.")

if __name__ == "__main__":
    main()
