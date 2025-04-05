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
        placeholder = Image.new("RGB", (100, 100), color=(100, 150, 200))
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
                print(f"Loaded {img_paths[i]}, size: {img.size}")
                # Ensure consistent image size
                img = img.resize((100, 100), Image.LANCZOS)
                images.append(img)
                labels.append(f"{celeb}{i+1}")
            except Exception as e:
                print(f"Error loading {img_paths[i] if i < len(img_paths) else 'unknown'}: {e}")
    
    print(f"✅ Loaded {len(encodings)} total face encodings")
    return np.array(encodings), images, labels

def plot_faces_tsne(encodings, images, labels, output_file="map.png"):
    """Create a t-SNE plot of face similarities with images displayed."""
    if len(encodings) < 3:
        print(f"❗ Not enough encodings to plot a map (need at least 3, got {len(encodings)})")
        return
    
    # Use appropriate perplexity for the data size
    perplexity = min(30, len(encodings) - 1)
    print(f"📊 Using perplexity = {perplexity}, for {len(encodings)} samples")
    
    # Generate 2D embedding using t-SNE
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42)
    reduced = tsne.fit_transform(encodings)
    
    # Normalize to [0, 1]
    x_min, x_max = reduced.min(0), reduced.max(0)
    reduced = (reduced - x_min) / (x_max - x_min)
    
    # Create large figure for better visibility
    plt.figure(figsize=(12, 12), dpi=150)
    
    # Create the main scatter plot to establish the axes
    plt.scatter(reduced[:, 0], reduced[:, 1], alpha=0)
    
    # Define image size in the plot
    box_size = 0.1
    
    # Add images to the plot
    fig = plt.gcf()
    ax = plt.gca()
    
    for i, ((x, y), img, label) in enumerate(zip(reduced, images, labels)):
        # Convert PIL Image to numpy array for matplotlib
        img_array = np.array(img)
        
        # Adjust position to prevent images from going off the edges
        x_pos = max(0, min(x, 1 - box_size))
        y_pos = max(0, min(y, 1 - box_size))
        
        # Create an inset axes for the image
        image_ax = fig.add_axes([x_pos, y_pos, box_size, box_size], anchor='NW')
        image_ax.imshow(img_array)
        image_ax.axis('off')
        
        # Add label below image
        ax.text(x_pos + box_size/2, y_pos - 0.02, label, 
                fontsize=8, ha='center', va='top', color='black',
                bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=1))
    
    plt.title("Face Similarity Map (similar faces are positioned closer)", fontsize=14)
    plt.axis('off')
    plt.tight_layout()
    
    # Save figure with high resolution
    plt.savefig(output_file, bbox_inches="tight", dpi=200)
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