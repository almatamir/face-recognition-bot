import os
import uuid
import face_recognition
import numpy as np
from PIL import Image, ImageDraw
from dotenv import load_dotenv
from telegram import Update, ReplyKeyboardMarkup, KeyboardButton
from telegram.ext import (
    ApplicationBuilder, CommandHandler, MessageHandler,
    ContextTypes, filters, ConversationHandler
)
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_distances

load_dotenv()
TOKEN = os.getenv("TELEGRAM_TOKEN")

ASK_IMAGE, ASK_NAME, RECOGNIZE_IMAGE, SIMILAR_CELEB = range(4)

known_face_encodings = []
known_face_names = []
user_face_encoding = {}
celeb_encodings = {}
celeb_images = {}

# Updated keyboard with Map button
keyboard = [
    [KeyboardButton("Add face")],
    [KeyboardButton("Recognize faces")],
    [KeyboardButton("Map faces")],  # New button
    [KeyboardButton("Reset faces")],
    [KeyboardButton("Similar celebs")]
]
reply_markup = ReplyKeyboardMarkup(keyboard, resize_keyboard=True)

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("What do you want to do?", reply_markup=reply_markup)

async def handle_buttons(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text
    if text == "Add face":
        await update.message.reply_text("Upload an image with a single face.")
        return ASK_IMAGE
    elif text == "Recognize faces":
        await update.message.reply_text("Upload an image with at least one face and I will recognize who is in it.")
        return RECOGNIZE_IMAGE
    elif text == "Reset faces":
        known_face_encodings.clear()
        known_face_names.clear()
        await update.message.reply_text("✅ All known faces have been reset.", reply_markup=reply_markup)
        return ConversationHandler.END
    elif text == "Similar celebs":
        await update.message.reply_text("Upload me a picture of a single person and I will find which celebs are similar to that person.")
        return SIMILAR_CELEB
    elif text == "Map faces":
        await generate_face_map(update, context)
        return ConversationHandler.END
    return ConversationHandler.END

async def add_face_step_1(update: Update, context: ContextTypes.DEFAULT_TYPE):
    image_path = await save_telegram_image(update)
    image = face_recognition.load_image_file(image_path)
    encodings = face_recognition.face_encodings(image)
    if len(encodings) != 1:
        os.remove(image_path)
        await update.message.reply_text("❌ Please upload an image with exactly ONE face.")
        return ASK_IMAGE
    user_id = update.message.from_user.id
    user_face_encoding[user_id] = encodings[0]
    
    # Save the image for the map visualization
    os.makedirs("faces", exist_ok=True)
    face_img = crop_face_from_image(image, encodings[0])
    face_img_path = f"faces/temp_face_{user_id}.jpg"
    face_img.save(face_img_path)
    context.user_data["face_img_path"] = face_img_path
    
    os.remove(image_path)
    await update.message.reply_text("Great. What's the name of the person in this image?")
    return ASK_NAME

async def add_face_step_2(update: Update, context: ContextTypes.DEFAULT_TYPE):
    name = update.message.text
    user_id = update.message.from_user.id
    if user_id in user_face_encoding:
        known_face_encodings.append(user_face_encoding[user_id])
        known_face_names.append(name)
        
        # Rename and keep the face image with proper name
        if "face_img_path" in context.user_data:
            old_path = context.user_data["face_img_path"]
            if os.path.exists(old_path):
                new_path = f"faces/{name}_{uuid.uuid4()}.jpg"
                os.rename(old_path, new_path)
                context.user_data.pop("face_img_path")
        
        del user_face_encoding[user_id]
    await update.message.reply_text("👍 Great. I will now remember this face.", reply_markup=reply_markup)
    return ConversationHandler.END

async def recognize_faces(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not known_face_encodings:
        await update.message.reply_text("I don't know any faces yet. Add some first!")
        return ConversationHandler.END
    image_path = await save_telegram_image(update)
    image = face_recognition.load_image_file(image_path)
    face_locations = face_recognition.face_locations(image)
    face_encodings = face_recognition.face_encodings(image, face_locations)
    names = []
    for face_encoding in face_encodings:
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=0.5)
        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
        if any(matches):
            best_match_index = np.argmin(face_distances)
            names.append(known_face_names[best_match_index])
        else:
            names.append("Unknown")
    if not names or all(n == "Unknown" for n in names):
        await update.message.reply_text("🤷 I don't recognize anyone in this image.")
    else:
        annotated_path = annotate_faces(image_path, face_locations, names)
        await update.message.reply_photo(photo=open(annotated_path, 'rb'))
        await update.message.reply_text(f"Found {len(names)} faces: {', '.join(names)}")
        os.remove(annotated_path)
    os.remove(image_path)
    await update.message.reply_text("What do you want to do next?", reply_markup=reply_markup)
    return ConversationHandler.END

async def find_similar_celeb(update: Update, context: ContextTypes.DEFAULT_TYPE):
    image_path = await save_telegram_image(update)
    image = face_recognition.load_image_file(image_path)
    encodings = face_recognition.face_encodings(image)
    if len(encodings) != 1:
        os.remove(image_path)
        await update.message.reply_text("❌ Please upload an image with exactly ONE face.")
        return SIMILAR_CELEB
    face_encoding = encodings[0]
    best_match_name = None
    best_distance = 1.0
    for celeb_name, enc_list in celeb_encodings.items():
        distances = face_recognition.face_distance(enc_list, face_encoding)
        if len(distances) > 0:
            avg_distance = np.mean(distances)
            if avg_distance < best_distance:
                best_distance = avg_distance
                best_match_name = celeb_name
    os.remove(image_path)
    if best_match_name and best_distance < 0.55:
        await update.message.reply_photo(
            photo=open(celeb_images[best_match_name], 'rb'),
            caption=f"The celeb that the person is most similar to is *{best_match_name.replace('_', ' ')}*",
            parse_mode='Markdown'
        )
    else:
        await update.message.reply_text("🤷 I couldn't find a similar celebrity.")
    await update.message.reply_text("What do you want to do next?", reply_markup=reply_markup)
    return ConversationHandler.END

async def generate_face_map(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if len(known_face_names) < 3:
        await update.message.reply_text("Please add at least 3 faces before generating a map.")
        return

    await update.message.reply_text("🔄 Generating face similarity map...")
    
    # Get known face images
    images = []
    for name in known_face_names:
        face_files = [f for f in os.listdir("faces") if f.startswith(f"{name}_")]
        if face_files:
            img = Image.open(os.path.join("faces", face_files[0])).convert("RGB")
            img = img.resize((40, 40), Image.LANCZOS if hasattr(Image, 'LANCZOS') else Image.ANTIALIAS)
            images.append(img)
        else:
            # Create placeholder if image not found
            placeholder = Image.new("RGB", (40, 40), color=(100, 150, 200))
            images.append(placeholder)
    
    # Generate the map
    map_path = "temp/face_map.png"
    create_face_map(known_face_encodings, images, known_face_names, map_path)
    
    # Send the map to the user
    await update.message.reply_photo(
        photo=open(map_path, 'rb'),
        caption="Face similarity map. Similar faces are positioned closer together."
    )
    os.remove(map_path)
    await update.message.reply_text("What do you want to do next?", reply_markup=reply_markup)

def create_face_map(encodings, images, labels, output_file):
    """Create a face similarity map visualization"""
    clusters = calculate_clusters(encodings)
    
    perplexity = min(30, len(encodings) - 1)
    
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
    
    # Make sure the directory exists
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    plt.savefig(output_file, bbox_inches="tight", dpi=200, facecolor='white')
    plt.close()

def calculate_clusters(encodings, n_clusters=None):
    """Calculate clusters for face encodings"""
    if n_clusters is None:
        n_clusters = max(3, min(len(encodings) // 3, 10))
    clustering = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward')
    return clustering.fit_predict(encodings)

def distribute_points(tsne_result, clusters, min_distance=0.05, max_iterations=20):
    """Distribute points to avoid overlapping"""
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

def crop_face_from_image(image_array, encoding):
    """Crop face from the image"""
    face_locations = face_recognition.face_locations(image_array)
    face_encodings = face_recognition.face_encodings(image_array, face_locations)
    
    pil_image = Image.fromarray(image_array)
    
    for (top, right, bottom, left), enc in zip(face_locations, face_encodings):
        if np.linalg.norm(enc - encoding) < 0.6:
            return pil_image.crop((left, top, right, bottom))
    
    return pil_image

async def save_telegram_image(update: Update):
    os.makedirs("temp", exist_ok=True)
    file_id = None
    if update.message.photo:
        file_id = update.message.photo[-1].file_id
    elif update.message.document and update.message.document.mime_type.startswith("image/"):
        file_id = update.message.document.file_id
    if not file_id:
        raise ValueError("No image found in update.")
    file = await update.message.get_bot().get_file(file_id)
    image_path = f"temp/{uuid.uuid4()}.jpg"
    await file.download_to_drive(image_path)
    return image_path

def annotate_faces(image_path, face_locations, names):
    image = Image.open(image_path)
    draw = ImageDraw.Draw(image)
    for (top, right, bottom, left), name in zip(face_locations, names):
        draw.rectangle(((left, top), (right, bottom)), outline="blue", width=2)
        draw.text((left + 5, bottom + 5), name, fill="blue")
    output_path = f"temp/annotated_{uuid.uuid4()}.jpg"
    image.save(output_path)
    return output_path

def load_celeb_encodings():
    root = "celebs"
    if not os.path.exists(root):
        print(f"Warning: Celebrity folder {root} does not exist")
        return
        
    for celeb_name in os.listdir(root):
        celeb_folder = os.path.join(root, celeb_name)
        if not os.path.isdir(celeb_folder):
            continue
        celeb_encodings[celeb_name] = []
        for img_file in os.listdir(celeb_folder):
            img_path = os.path.join(celeb_folder, img_file)
            try:
                image = face_recognition.load_image_file(img_path)
                encodings = face_recognition.face_encodings(image)
                if encodings:
                    celeb_encodings[celeb_name].append(encodings[0])
                    if celeb_name not in celeb_images:
                        celeb_images[celeb_name] = img_path
            except Exception as e:
                print(f"Error loading {img_path}: {e}")

def main():
    # Create necessary directories
    os.makedirs("temp", exist_ok=True)
    os.makedirs("faces", exist_ok=True)
    
    load_celeb_encodings()
    app = ApplicationBuilder().token(TOKEN).build()
    conv_handler = ConversationHandler(
        entry_points=[
            MessageHandler(filters.TEXT & filters.Regex("^(Add face|Recognize faces|Reset faces|Similar celebs|Map faces)$"), handle_buttons)
        ],
        states={
            ASK_IMAGE: [MessageHandler(filters.PHOTO | filters.Document.IMAGE, add_face_step_1)],
            ASK_NAME: [MessageHandler(filters.TEXT & ~filters.COMMAND, add_face_step_2)],
            RECOGNIZE_IMAGE: [MessageHandler(filters.PHOTO | filters.Document.IMAGE, recognize_faces)],
            SIMILAR_CELEB: [MessageHandler(filters.PHOTO | filters.Document.IMAGE, find_similar_celeb)]
        },
        fallbacks=[CommandHandler("start", start)],
    )
    app.add_handler(CommandHandler("start", start))
    app.add_handler(conv_handler)
    print("🤖 Bot is running... Press Ctrl+C to stop.")
    app.run_polling()

if __name__ == "__main__":
    main()