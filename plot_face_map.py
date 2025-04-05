import os
import numpy as np
import face_recognition
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from PIL import Image
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

# Import face encodings from telegram_bot
from telegram_bot import (
    known_face_encodings, known_face_names,
    celeb_encodings, celeb_images, load_celeb_encodings
)

def load_all_encodings():
    """Load all face encodings and corresponding images from known faces and celebrities."""
    encodings = []
    images = []
    labels = []
    
    # Force-load celebrity encodings
    load_celeb_encodings()
    
    print("Loading known face encodings...")
    # Add user-known faces (using placeholder image)
    for name, encoding in zip(known_face_names, known_face_encodings):
        encodings.append(encoding)
        placeholder = Image.new("RGB", (40, 40), color=(100, 150, 200))
        images.append(placeholder)
        labels.append(name)
    
    print("Loading celebrity face encodings...")
    # Add celeb faces with unique image for each encoding
    for celeb, enc_list in celeb_encodings.items():
        celeb_folder = os.path.join("celebs", celeb)
        if not os.path.exists(celeb_folder):
            print(f"Warning: Celebrity folder {celeb_folder} does not exist")
            continue
            
        img_files = [f for f in os.listdir(celeb_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        img_paths = [os.path.join(celeb_folder, f) for f in img_files]
        
        # If we have more encodings than images, use only as many encodings as we have images
        num_to_use = min(len(enc_list), len(img_paths))
        
        for i in range(num_to_use):
            try:
                encodings.append(enc_list[i])
                img = Image.open(img_paths[i]).convert("RGB")
                # Make images smaller - resize to 40x40
                img = img.resize((40, 40), Image.LANCZOS)
                images.append(img)
                labels.append(f"{celeb}{i+1}")
            except Exception as e:
                print(f"Error loading {img_paths[i] if i < len(img_paths) else 'unknown'}: {e}")
    
    print(f"✅ Loaded {len(encodings)} total face encodings")
    return np.array(encodings), images, labels

def distribute_points(tsne_result, min_distance=0.05, max_iterations=20):
    positions = tsne_result.copy()
    n_points = positions.shape[0]

    for _ in range(max_iterations):
        moved = False
        for i in range(n_points):
            for j in range(i + 1, n_points):
                diff = positions[i] - positions[j]
                dist = np.linalg.norm(diff)

                if dist < min_distance:
                    if dist == 0:
                        direction = np.random.rand(2)
                    else:
                        direction = diff / dist

                    shift = (min_distance - dist) * 0.25  # soften repulsion
                    positions[i] += direction * shift
                    positions[j] -= direction * shift
                    moved = True

        # After one full iteration, optionally clip
        positions = np.clip(positions, 0.01, 0.99)

        if not moved:
            break

    return positions

def plot_faces_tsne(encodings, images, labels, output_file="map.png"):
    """Create a t-SNE plot of face similarities with images displayed."""
    if len(encodings) < 3:
        print(f"❗ Not enough encodings to plot a map (need at least 3, got {len(encodings)})")
        return
    
    # Use appropriate perplexity for the data size
    perplexity = min(30, len(encodings) - 1)
    print(f"📊 Using perplexity = {perplexity}, for {len(encodings)} samples")
    
    # Generate 2D embedding using t-SNE
    # Increase early_exaggeration to make clusters more distinct
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42, 
                early_exaggeration=15, learning_rate=200)
    reduced = tsne.fit_transform(encodings)
    
    # Normalize to [0, 1]
    x_min, x_max = reduced.min(0), reduced.max(0)
    reduced = (reduced - x_min) / (x_max - x_min)
    
    # Distribute points to avoid overlap with more aggressive spacing
    distributed = distribute_points(reduced, min_distance=0.12, max_iterations=30)
    
    # Create figure with a white background and no axes
    plt.figure(figsize=(15, 15), dpi=150, facecolor='white')
    ax = plt.gca()
    ax.set_axis_off()  # Remove all axes
    
    # Define image size and label parameters
    box_size = 0.04  # Size of image
    label_box_height = 0.02  # Height of label box
    gap = 0.001  # Tiny gap between image and label
    
    # Add images with labels directly underneath
    fig = plt.gcf()
    
    for i, ((x, y), img, label) in enumerate(zip(distributed, images, labels)):
        # Convert PIL Image to numpy array for matplotlib
        img_array = np.array(img)
        
        # Create an inset axes for the image
        image_ax = fig.add_axes([x, y, box_size, box_size], anchor='NW')
        image_ax.imshow(img_array)
        image_ax.axis('off')  # Turn off axes for each image
        
        # Create another inset axes for the label directly beneath the image
        # This creates a more controlled placement than using text()
        label_ax = fig.add_axes([x, y - label_box_height - gap, box_size, label_box_height], anchor='NW')
        label_ax.text(0.5, 0.5, label, ha='center', va='center', fontsize=7)
        label_ax.axis('off')  # Hide the axes
        label_ax.set_facecolor('white')  # White background for better visibility
    
    plt.title("Face Similarity Map (similar faces are positioned closer)", fontsize=14)
    plt.axis('off')  # Ensure axes are off
    plt.tight_layout()
    
    # Save figure with high resolution and white background
    plt.savefig(output_file, bbox_inches="tight", dpi=200, facecolor='white')
    plt.close()
    print(f"✅ Map saved as: {output_file}")

def main():
    """Main function to generate the face similarity map."""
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