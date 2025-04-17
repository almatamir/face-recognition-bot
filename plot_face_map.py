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
    """Crop a face from an image based on its encoding with padding."""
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
            
            # Crop with padding
            return image.crop((new_left, new_top, new_right, new_bottom))
    return image

def load_user_uploaded_faces():
    """Load face encodings and images from the provided image paths."""
    encodings = []
    images = []
    labels = []
    original_paths = []  # Store original paths to track source files

    path_file = "temp/image_paths.txt"
    if not os.path.exists(path_file):
        print("❌ No image_paths.txt found.")
        return np.array([]), [], [], []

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
                original_paths.append(img_path)
        except Exception as e:
            print(f"❌ Error processing {line}: {e}")

    print(f"✅ Loaded {len(encodings)} face(s) with names.")
    return np.array(encodings) if encodings else np.array([]), images, labels, original_paths

def load_celebs_directory(celebs_dir="celebs"):
    """Load celeb faces from the celebs directory."""
    encodings = []
    images = []
    labels = []
    original_paths = []  # Store original paths to track source files
    
    if not os.path.exists(celebs_dir):
        print(f"❌ Directory not found: {celebs_dir}")
        return np.array([]), [], [], []
    
    # Process each subdirectory as a celebrity
    for celeb_name in os.listdir(celebs_dir):
        celeb_path = os.path.join(celebs_dir, celeb_name)
        if not os.path.isdir(celeb_path):
            continue
        
        print(f"📸 Processing {celeb_name}...")
        
        # Process each image in the celebrity's directory
        for img_file in os.listdir(celeb_path):
            if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(celeb_path, img_file)
                try:
                    image = face_recognition.load_image_file(img_path)
                    face_encs = face_recognition.face_encodings(image)
                    
                    if not face_encs:
                        print(f"⚠️ No faces found in {img_path}")
                        continue
                    
                    for enc in face_encs:
                        encodings.append(enc)
                        pil_img = Image.open(img_path).convert("RGB")
                        face_img = crop_face(pil_img, enc).resize((40, 40), Image.LANCZOS)
                        images.append(face_img)
                        labels.append(celeb_name)
                        original_paths.append(img_path)
                except Exception as e:
                    print(f"❌ Error processing {img_path}: {e}")
    
    print(f"✅ Loaded {len(encodings)} face(s) from {celebs_dir}")
    return np.array(encodings) if encodings else np.array([]), images, labels, original_paths

def add_sequential_numbers_to_labels(labels, original_paths):
    """Add sequential numbers to labels for images from the same source."""
    # Create a dictionary to track counts for each label
    label_counters = {}
    # Create a dictionary to track directories for each label
    label_dirs = {}
    
    # Group images by both label and directory
    for i, (label, path) in enumerate(zip(labels, original_paths)):
        dir_path = os.path.dirname(path)
        
        # Initialize if not exists
        if label not in label_dirs:
            label_dirs[label] = {}
        
        if dir_path not in label_dirs[label]:
            label_dirs[label][dir_path] = []
            
        # Add index to the directory group
        label_dirs[label][dir_path].append(i)
    
    # Create new numbered labels
    numbered_labels = labels.copy()
    
    # For each label and its directories
    for label, dirs in label_dirs.items():
        # For each directory containing this label
        for dir_path, indices in dirs.items():
            # If more than one image with the same label in this directory, add numbering
            if len(indices) > 1:
                for count, idx in enumerate(indices, 1):
                    numbered_labels[idx] = f"{label} #{count}"
            # If just one image, no number needed
            else:
                numbered_labels[indices[0]] = label
    
    return numbered_labels

def calculate_clusters(encodings, n_clusters=None):
    """Calculate clusters for the face encodings."""
    if n_clusters is None:
        n_clusters = max(2, min(len(encodings) // 2, 8))
    clustering = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward')
    return clustering.fit_predict(encodings)

def distribute_points(tsne_result, clusters, min_density_distance=0.08, max_iterations=40):
    """Distribute points with dynamic spacing based on density."""
    positions = tsne_result.copy()
    n_points = positions.shape[0]
    
    # Calculate local density for each point
    density = np.zeros(n_points)
    for i in range(n_points):
        for j in range(n_points):
            if i != j:
                dist = np.linalg.norm(positions[i] - positions[j])
                density[i] += np.exp(-dist * 5)  # Exponential decay
    
    # Normalize density
    if np.max(density) > 0:
        density = density / np.max(density)
    
    # Calculate dynamic sizes based on density
    sizes = np.ones(n_points)
    for i in range(n_points):
        # Smaller sizes in dense areas, but not too small
        sizes[i] = 0.9 + 0.3 * (1 - min(density[i], 0.9))
    
    # Distribution algorithm with dynamic distances
    for _ in range(max_iterations):
        moved = False
        for i in range(n_points):
            for j in range(i + 1, n_points):
                diff = positions[i] - positions[j]
                dist = np.linalg.norm(diff)
                
                # Dynamic minimum distance based on density and cluster
                if clusters[i] == clusters[j]:
                    # Similar items can be closer
                    local_min_dist = min_density_distance * 0.6 * (sizes[i] + sizes[j]) / 2
                else:
                    # Different clusters should be further apart
                    local_min_dist = min_density_distance * 1.2 * (sizes[i] + sizes[j]) / 2
                
                if dist < local_min_dist:
                    direction = diff / dist if dist != 0 else np.random.rand(2)
                    shift = (local_min_dist - dist) * 0.3
                    positions[i] += direction * shift
                    positions[j] -= direction * shift
                    moved = True
        
        if not moved:
            break
    
    return positions, sizes
def plot_faces_tsne(encodings, images, labels, original_paths, output_file="map.png"):
    """Plot faces in a 2D space using t-SNE with dynamic sizing and numbered labels."""
    if len(encodings) < 2:
        print(f"❗ Need at least 2 faces to generate map (got {len(encodings)}).")
        return

    # Add sequential numbers to labels
    numbered_labels = add_sequential_numbers_to_labels(labels, original_paths)

    clusters = calculate_clusters(encodings)
    print(f"🔍 Clusters found: {len(np.unique(clusters))}")

    # IMPORTANT: Ensure perplexity is always less than n_samples
    n_samples = len(encodings)
    perplexity = min(30, max(5, n_samples - 1))
    print(f"📊 Using perplexity: {perplexity} for {n_samples} samples")
    
    tsne = TSNE(
        n_components=2, 
        perplexity=perplexity, 
        random_state=42, 
        init='random', 
        learning_rate='auto',
        n_iter=2000
    )
    
    # Calculate cosine similarities
    similarities = 1 - cosine_distances(encodings)

    # Make similar faces more influential
    similarity_boost = np.power(similarities, 5).mean(axis=1)[:, np.newaxis] + 0.1
    enhanced_encodings = encodings * similarity_boost

    # TSNE projection
    reduced = tsne.fit_transform(enhanced_encodings)

    # Apply cluster pull - similar items closer together
    for cluster_id in np.unique(clusters):
        cluster_indices = np.where(clusters == cluster_id)[0]
        cluster_points = reduced[cluster_indices]
        if len(cluster_points) > 1:
            centroid = np.mean(cluster_points, axis=0)
            for idx in cluster_indices:
                reduced[idx] = reduced[idx] * 0.3 + centroid * 0.7
    
    # Get natural bounds of the data before normalization
    data_min, data_max = reduced.min(0), reduced.max(0)
    data_range = data_max - data_min
    
    # Add padding around the natural bounds (20%)
    padding = data_range * 0.2
    padded_min = data_min - padding
    padded_max = data_max + padding
    
    # Normalize with padded bounds to preserve outliers
    normalized = (reduced - padded_min) / (padded_max - padded_min)
    
    # Now distribute points with dynamic sizing
    distributed, sizes = distribute_points(normalized, clusters)
    
    # Create figure with higher DPI for better quality
    plt.figure(figsize=(16, 16), dpi=200)
    fig = plt.gcf()
    ax = plt.gca()
    ax.set_axis_off()
    
    # CHANGE 1: Reduce base box size to make images smaller
    base_box_size = 0.035  # Reduced from 0.045
    base_label_height = 0.022
    gap = 0.002

    # Add title
    plt.figtext(0.02, 0.98, "Face Similarity Map (similar faces are positioned closer)", 
                fontsize=14, fontweight='bold', ha='left', va='top',
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='black', boxstyle='round,pad=0.5'))

    # Draw images with dynamic sizing - with higher minimum sizes
    for (x, y), img, label, size_factor in zip(distributed, images, numbered_labels, sizes):
        # Dynamic box size based on density
        box_size = base_box_size * size_factor
        label_box_height = base_label_height * size_factor
        
        # CHANGE 2: Make image size smaller
        img_size = max(32, int(40 * size_factor))  # Reduced from max(40, int(48 * size_factor))
        img = img.resize((img_size, img_size), Image.LANCZOS)
        img_array = np.array(img)
        
        # Center the image on the point coordinates
        image_ax = fig.add_axes([x - box_size/2, y - box_size/2, box_size, box_size], anchor='NW')
        image_ax.imshow(img_array)
        image_ax.axis('off')

        # CHANGE 3: Add a thicker, more distinct black border around the image
        image_ax.patch.set_edgecolor('black')
        image_ax.patch.set_linewidth(2)  # Increased from 1 to 2 for a more visible border

        # Scale font size with image size - with higher minimum
        font_size = max(7, 8 * size_factor)
        
        label_ax = fig.add_axes([x - box_size/2, y - box_size/2 - label_box_height - gap, box_size, label_box_height], anchor='NW')
        label_ax.text(0.5, 0.5, label, ha='center', va='center', fontsize=font_size,
                      bbox=dict(facecolor='white', edgecolor='black', alpha=0.9, boxstyle='round,pad=0.3'))
        label_ax.axis('off')

    plt.tight_layout()
    plt.savefig(output_file, bbox_inches='tight')
    plt.close()
    print(f"✅ Map saved to: {output_file}")
    
def generate_combined_map(output_file="map.png", celebs_dir="celebs"):
    """Combine both user-uploaded faces and celeb directory faces into one map."""
    print("🔍 Generating combined face map (user uploads + celeb directory)...")
    
    # Load user uploaded faces first
    user_encodings, user_images, user_labels, user_paths = load_user_uploaded_faces()
    print(f"👤 Loaded {len(user_images)} user-uploaded faces")
    
    # Then load faces from celebs directory
    celeb_encodings, celeb_images, celeb_labels, celeb_paths = load_celebs_directory(celebs_dir)
    print(f"🌟 Loaded {len(celeb_images)} celebrity faces")
    
    # Combine all faces
    if len(user_encodings) > 0 and len(celeb_encodings) > 0:
        all_encodings = np.vstack([user_encodings, celeb_encodings])
        all_images = user_images + celeb_images
        all_labels = user_labels + celeb_labels
        all_paths = user_paths + celeb_paths
    elif len(user_encodings) > 0:
        all_encodings = user_encodings
        all_images = user_images
        all_labels = user_labels
        all_paths = user_paths
    elif len(celeb_encodings) > 0:
        all_encodings = celeb_encodings
        all_images = celeb_images
        all_labels = celeb_labels
        all_paths = celeb_paths
    else:
        print("❌ No faces found to map!")
        return False
    
    # Generate the map
    if len(all_encodings) > 1:
        plot_faces_tsne(all_encodings, all_images, all_labels, all_paths, output_file)
        return True
    else:
        print("❌ Not enough faces to generate a map.")
        return False

def main():
    """Main function to generate face maps."""
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--celebs-only":
        # Only process celebs directory
        celebs_dir = "celebs" if len(sys.argv) <= 2 else sys.argv[2]
        print(f"🌟 Processing celebrity directory: {celebs_dir}")
        celeb_encodings, celeb_images, celeb_labels, celeb_paths = load_celebs_directory(celebs_dir)
        if len(celeb_encodings) > 1:
            plot_faces_tsne(celeb_encodings, celeb_images, celeb_labels, celeb_paths, "celebs_map.png")
    else:
        # Default behavior: process user-uploaded images only
        print("🧠 Generating face map from user-uploaded images...")
        encs, imgs, labels, paths = load_user_uploaded_faces()
        if len(encs) > 1:
            plot_faces_tsne(encs, imgs, labels, paths)
        else:
            print("❌ Not enough faces to generate a map.")

if __name__ == "__main__":
    main()