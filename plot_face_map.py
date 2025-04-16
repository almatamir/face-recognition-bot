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
            # Add some padding around the face
            height, width = bottom - top, right - left
            padding_h = int(height * 0.3)
            padding_w = int(width * 0.3)
            
            # Calculate new boundaries with padding
            new_top = max(0, top - padding_h)
            new_bottom = min(image.height, bottom + padding_h)
            new_left = max(0, left - padding_w)
            new_right = min(image.width, right + padding_w)
            
            # Crop with padding and return higher resolution image
            return image.crop((new_left, new_top, new_right, new_bottom))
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
    # Calculate cosine similarities (1 = same, 0 = orthogonal)
    similarities = 1 - cosine_distances(encodings)

    # Use similarity-weighted average to enhance clusters
    weights = np.power(similarities, 4)  # increase power to amplify closeness
    np.fill_diagonal(weights, 0)  # ignore self-similarity

    # Weighted embedding: each encoding pulled toward its similar neighbors
    weighted_encodings = np.dot(weights, encodings) / (weights.sum(axis=1, keepdims=True) + 1e-8)
    blended_encodings = (0.3 * encodings + 0.7 * weighted_encodings)  # blend original + cluster pull

    # TSNE projection
    reduced = tsne.fit_transform(blended_encodings)

    x_min, x_max = reduced.min(0), reduced.max(0)
    reduced = (reduced - x_min) / (x_max - x_min)

    # Strong cluster pull
    for cluster_id in np.unique(clusters):
        cluster_points = reduced[clusters == cluster_id]
        if len(cluster_points) > 1:
            centroid = np.mean(cluster_points, axis=0)
            for idx in np.where(clusters == cluster_id)[0]:
                reduced[idx] = reduced[idx] * 0.3 + centroid * 0.7
            # REMOVED: The problematic line that was using idx outside its scope

    distributed = distribute_points(reduced, clusters)

    # Increase the figure size for a larger output image
    plt.figure(figsize=(16, 16), dpi=180)  # Increased from 12x12, dpi 150
    fig = plt.gcf()
    ax = plt.gca()
    ax.set_axis_off()

    # Increase the box size for larger face images
    box_size = 0.09  # Increased from 0.05
    label_box_height = 0.03  # Increased from 0.02
    gap = 0.001

    # Adjust the spacing to prevent overlap with larger boxes
    positions = distributed.copy()
    n_points = positions.shape[0]
    spacing_factor = 1.1
    
    plt.figtext(0.02, 0.98, "Face Similarity Map (similar faces are positioned closer)", 
                fontsize=14, fontweight='bold', ha='left', va='top',
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='black', boxstyle='round,pad=0.5'))

    
    # Spread points further apart to accommodate larger images
    for i in range(n_points):
        positions[i] = (positions[i] - 0.5) * spacing_factor + 0.5
    
    # Clip to ensure all points remain within bounds with padding
    positions = np.clip(positions, 0.05 + box_size/2, 0.95 - box_size/2)

    for (x, y), img, label in zip(positions, images, labels):
        # Resize image to larger dimension while preserving aspect ratio
        img = img.resize((80, 80), Image.LANCZOS)  # Increased from 40x40
        img_array = np.array(img)
        
        # Center the image on the point coordinates
        image_ax = fig.add_axes([x - box_size/2, y - box_size/2, box_size, box_size], anchor='NW')
        image_ax.imshow(img_array)
        image_ax.axis('off')

        # Add a border around the image
        image_ax.patch.set_edgecolor('black')
        image_ax.patch.set_linewidth(1)

        label_ax = fig.add_axes([x - box_size/2, y - box_size/2 - label_box_height - gap, box_size, label_box_height], anchor='NW')
        label_ax.text(0.5, 0.5, label, ha='center', va='center', fontsize=10,  # Increased font size from 6
                      bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.3'))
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