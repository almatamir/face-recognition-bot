# === Imports ===
# Core functionality and face/image processing
import os
import uuid
import shutil
import numpy as np
import face_recognition
from PIL import Image, ImageDraw
from dotenv import load_dotenv
import random
from telegram import InputMediaPhoto



# Telegram bot framework
from telegram import Update, ReplyKeyboardMarkup, KeyboardButton
from telegram.ext import (
    ApplicationBuilder, CommandHandler, MessageHandler,
    ContextTypes, filters, ConversationHandler
)

# === Load API token from .env file ===
load_dotenv()
TOKEN = os.getenv("TELEGRAM_TOKEN")

# === Bot conversation states ===
ASK_IMAGE, ASK_NAME, RECOGNIZE_IMAGE, LOOKALIKE_IMAGE = range(4)

# === Data Structures ===
known_face_encodings = []       # All saved face vectors
known_face_names = []           # Their matching names
user_face_encoding = {}         # Temporarily stores a user's latest encoding
uploaded_image_paths = []       # Stores paths to saved user images
face_name_map = []              # (name, image path) tuples for generating maps

# === Additional structures for celebs directory ===
celeb_face_encodings = []       # Face vectors for celebs from directory
celeb_face_names = []           # Names of celebs from directory
celeb_image_paths = []          # Paths to celebs directory images

# === Custom Keyboard Buttons ===
keyboard = [
    [KeyboardButton("Add face")],
    [KeyboardButton("Recognize faces")],
    [KeyboardButton("Reset faces")],
    [KeyboardButton("Map")],
    [KeyboardButton("List celebs")],
    [KeyboardButton("Similarity guess")],
    [KeyboardButton("Similar faces")],
    [KeyboardButton("Instructions")]
]
reply_markup = ReplyKeyboardMarkup(keyboard, resize_keyboard=True)
def load_celebs_from_directory():
    celebs_dir = "celebs"
    if not os.path.exists(celebs_dir):
        print(f"Warning: Celebs directory '{celebs_dir}' not found. Creating it.")
        os.makedirs(celebs_dir, exist_ok=True)
        return False
    
    # Clear existing celebs data
    celeb_face_encodings.clear()
    celeb_face_names.clear()
    celeb_image_paths.clear()
    
    loaded_count = 0
    
    # Use a counter for each directory to number the faces
    dir_counters = {}
    
    # Walk through all subdirectories
    for root, dirs, files in os.walk(celebs_dir):
        # Get the directory name (which should be the celeb category)
        dir_name = os.path.basename(root)
        if dir_name == celebs_dir:  # Skip the root celebs directory itself
            continue
            
        # Initialize counter for this directory if needed
        if dir_name not in dir_counters:
            dir_counters[dir_name] = 1
            
        for filename in files:
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                filepath = os.path.join(root, filename)
                try:
                    # Use directory name and number for the celebrity name
                    name = f"{dir_name} {dir_counters[dir_name]}"
                    dir_counters[dir_name] += 1
                    
                    # Load and encode face
                    image = face_recognition.load_image_file(filepath)
                    encodings = face_recognition.face_encodings(image)
                    
                    if len(encodings) == 1:
                        celeb_face_encodings.append(encodings[0])
                        celeb_face_names.append(name)
                        celeb_image_paths.append(filepath)
                        loaded_count += 1
                    
                except Exception as e:
                    print(f"Error processing {filepath}: {e}")
    
    print(f"Loaded {loaded_count} celebs from directory")
    return loaded_count > 0

# === /start command ===
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    # Load celebs from directory on start
    load_celebs_from_directory()
    await update.message.reply_text("👋 Hi! What would you like to do?", reply_markup=reply_markup)

# === Button Handling Logic ===
async def handle_buttons(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text

    # 1. Add a new face
    text = update.message.text

    if text == "Add face":
        # If a photo was uploaded earlier, jump straight to processing
        if 'last_uploaded_image' in context.user_data:
            return await add_face_step_1(update, context)
        else:
            await update.message.reply_text("📸 Please upload a photo with exactly ONE face.")
            return ASK_IMAGE

    elif text == "Recognize faces":
        # Combine user-uploaded faces and celebs directory faces
        all_encodings = known_face_encodings + celeb_face_encodings
        all_names = known_face_names + celeb_face_names
        
        if not all_encodings:
            await update.message.reply_text("⚠️ I don't know any faces yet. Add some first!", reply_markup=reply_markup)
            return ConversationHandler.END

        if 'last_uploaded_image' in context.user_data:
            return await recognize_faces(update, context)
        else:
            await update.message.reply_text("🕵️‍♂️ Send me an image and I'll try to recognize who's in it.")
            return RECOGNIZE_IMAGE

    elif text == "Similar faces":
        # We'll always have directory celebs available, so no need to check
        if 'last_uploaded_image' in context.user_data:
            return await handle_lookalike(update, context)
        else:
            await update.message.reply_text("📸 Send me a photo with ONE face, and I'll tell you who you most look like.")
            return LOOKALIKE_IMAGE

    # 4. Reset everything
    elif text == "Reset faces":
        if not known_face_encodings and not uploaded_image_paths:
            await update.message.reply_text("ℹ️ No faces to reset. You haven't added any faces yet.")
            return ConversationHandler.END

        # Clear memory and delete saved temp images
        known_face_encodings.clear()
        known_face_names.clear()
        uploaded_image_paths.clear()
        face_name_map.clear()

        # Delete all files in temp/
        if os.path.exists("temp"):
            for filename in os.listdir("temp"):
                file_path = os.path.join("temp", filename)
                try:
                    if os.path.isfile(file_path) or os.path.islink(file_path):
                        os.unlink(file_path)
                    elif os.path.isdir(file_path):
                        shutil.rmtree(file_path)
                except Exception as e:
                    print(f"Error deleting {file_path}: {e}")

        # Optionally clear face_images/
        if os.path.exists("face_images"):
            for filename in os.listdir("face_images"):
                file_path = os.path.join("face_images", filename)
                try:
                    if os.path.isfile(file_path):
                        os.unlink(file_path)
                except Exception as e:
                    print(f"Error deleting {file_path}: {e}")

        # Reload celebs from directory
        load_celebs_from_directory()

        await update.message.reply_text("✅ All saved faces and images have been completely cleared.", reply_markup=reply_markup)
        return ConversationHandler.END

    # 5. Generate face similarity map
    elif text == "Map":
        # Create temp directory if it doesn't exist
        os.makedirs("temp", exist_ok=True)
        
        # Write image paths for user-uploaded faces (even if empty)
        with open("temp/image_paths.txt", "w") as f:
            for name, path in face_name_map:
                f.write(f"{name}|{path}\n")
        
        # Remove old map if it exists
        if os.path.exists("map.png"):
            os.remove("map.png")
        
        await update.message.reply_text("🧠 Creating your face map... hang tight! 🗺️")
        
        try:
            # Import the updated mapping function
            from plot_face_map import generate_combined_map
            
            # Generate the map - this should work with either user faces, celeb faces, or both
            if generate_combined_map("map.png", "celebs"):
                await update.message.reply_photo(photo=open("map.png", "rb"))
                await update.message.reply_text("✅ Here's your face similarity map!")
            else:
                await update.message.reply_text("🚫 Not enough faces found to generate a map. Please add some faces first.", reply_markup=reply_markup)
        except Exception as e:
            await update.message.reply_text(f"⚠️ Oops, something went wrong: {e}", reply_markup=reply_markup)
        
        return ConversationHandler.END
    # 6. List all saved celeb names

    elif text == "List celebs":
        user_uploaded = len(known_face_names)
        
        if user_uploaded == 0:
            await update.message.reply_text("😢 You haven't added any celebs yet.", reply_markup=reply_markup)
        else:
            names = ", ".join(known_face_names)
            message = f"🌟 You've uploaded {user_uploaded} celebs:\n{names}"
            await update.message.reply_text(message, reply_markup=reply_markup)
        return ConversationHandler.END
    
    elif text == "Similarity guess":
        return await start_similarity_game(update, context)

        
    elif text == "Instructions":
        await update.message.reply_text(
                        """🧠 *What I Can Do*:

            📸 *Add face* — Upload a photo with one face and give it a name so I can remember it.

            🕵️ *Recognize faces* — Upload a group photo and I'll label any faces I recognize.
            
            🧹 *Reset faces* — Clears all saved faces.
            
            🗺️ *Map* — Creates a similarity map of all added faces and celebs directory faces.
            
            📋 *List celebs* — Shows the celebs I currently know (both uploaded and from directory).
            
            :) *Similarity guess* — I will show you two celebs pictures, and you will guess their similarity!
            
            👯 *Similar faces* — Upload a face and I'll tell you which saved celeb you most look like.

            📖 *Instructions* — You're reading them 😉
            """,
            parse_mode="Markdown",
            reply_markup=reply_markup
        )
        return ConversationHandler.END


    return ConversationHandler.END

# === Step 1: Add a face image ===
async def add_face_step_1(update: Update, context: ContextTypes.DEFAULT_TYPE):
    # Use saved image if it exists
    if 'last_uploaded_image' in context.user_data:
        image_path = context.user_data.pop('last_uploaded_image')
    else:
        image_path = await save_telegram_image(update)

    image = face_recognition.load_image_file(image_path)
    encodings = face_recognition.face_encodings(image)

    if len(encodings) != 1:
        os.remove(image_path)
        await update.message.reply_text("❌ Please upload an image with exactly ONE face.")
        return ASK_IMAGE

    user_id = update.message.from_user.id
    user_face_encoding[user_id] = encodings[0]

    await update.message.reply_text("📝 Got it! What name should I remember this face by?")
    return ASK_NAME

# === Step 2: Save the face with a name ===
async def add_face_step_2(update: Update, context: ContextTypes.DEFAULT_TYPE):
    name = update.message.text
    if uploaded_image_paths:
        last_uploaded_path = uploaded_image_paths[-1]
        face_name_map.append((name, last_uploaded_path))

    user_id = update.message.from_user.id
    if user_id in user_face_encoding:
        known_face_encodings.append(user_face_encoding[user_id])
        known_face_names.append(name)
        del user_face_encoding[user_id]

    await update.message.reply_text(f"🎉 Saved *{name}*! I'll remember this face from now on.", parse_mode="Markdown", reply_markup=reply_markup)
    return ConversationHandler.END

# === Recognize known faces in uploaded photo ===
async def recognize_faces(update: Update, context: ContextTypes.DEFAULT_TYPE):
    # Combine user-uploaded faces and celebs directory faces
    all_encodings = known_face_encodings + celeb_face_encodings
    all_names = known_face_names + celeb_face_names
    
    if not all_encodings:
        await update.message.reply_text("⚠️ I don't know any faces yet. Add some first!", reply_markup=reply_markup)
        return ConversationHandler.END

    # Use saved image if available
    if 'last_uploaded_image' in context.user_data:
        image_path = context.user_data.pop('last_uploaded_image')
    else:
        image_path = await save_telegram_image(update)

    image = face_recognition.load_image_file(image_path)
    face_locations = face_recognition.face_locations(image)
    face_encodings = face_recognition.face_encodings(image, face_locations)

    if len(face_encodings) == 0:
        await update.message.reply_text("😕 I couldn't detect any faces in that image.", reply_markup=reply_markup)
        os.remove(image_path)
        return ConversationHandler.END

    names = []
    for face_encoding in face_encodings:
        matches = face_recognition.compare_faces(all_encodings, face_encoding, tolerance=0.6)
        face_distances = face_recognition.face_distance(all_encodings, face_encoding)

        if any(matches):
            best_match_index = np.argmin(face_distances)
            matched_name = all_names[best_match_index]
            names.append(matched_name)
        else:
            names.append("Unknown")

    if all(n == "Unknown" for n in names):
        await update.message.reply_text("🤷 I don't recognize anyone in this image.", reply_markup=reply_markup)
    else:
        annotated_path = annotate_faces(image_path, face_locations, names)
        await update.message.reply_photo(photo=open(annotated_path, 'rb'))
        await update.message.reply_text(f"🧠 I recognized {len(names)} face(s): {', '.join(names)}")
        os.remove(annotated_path)

    os.remove(image_path)
    return ConversationHandler.END


# === Save image sent via Telegram ===
async def save_telegram_image(update: Update):
    os.makedirs("temp", exist_ok=True)
    file_id = None

    # Extract the file ID
    if update.message.photo:
        file_id = update.message.photo[-1].file_id
    elif update.message.document and update.message.document.mime_type.startswith("image/"):
        file_id = update.message.document.file_id
    if not file_id:
        raise ValueError("No image found in update.")

    file = await update.message.get_bot().get_file(file_id)
    image_path = f"temp/{uuid.uuid4()}.jpg"
    await file.download_to_drive(image_path)
    uploaded_image_paths.append(image_path)
    return image_path

# === Annotate faces in an image ===
def annotate_faces(image_path, face_locations, names):
    image = Image.open(image_path)
    draw = ImageDraw.Draw(image)
    
    # Add font with a larger size
    try:
        from PIL import ImageFont
        # Try to use a common font that would be available on most systems
        font = ImageFont.truetype("Arial.ttf", 24)  # Size 24 should be much larger
    except Exception:
        # Fallback to default font if unable to load Arial
        font = None
    
    for (top, right, bottom, left), name in zip(face_locations, names):
        # Draw the rectangle around the face
        draw.rectangle(((left, top), (right, bottom)), outline="blue", width=3)  # Increased outline width to 3
        
        # Draw text with the larger font
        text_position = (left + 5, bottom + 5)
        draw.text(text_position, name, fill="blue", font=font)
        
        # Optionally add a background for better readability
        # text_width, text_height = draw.textsize(name, font=font)
        # draw.rectangle(((left + 5, bottom + 5), (left + 5 + text_width, bottom + 5 + text_height)), fill="white")
        # draw.text(text_position, name, fill="blue", font=font)
    
    output_path = f"temp/annotated_{uuid.uuid4()}.jpg"
    image.save(output_path)
    return output_path

# === Find best lookalike face ===
async def handle_lookalike(update: Update, context: ContextTypes.DEFAULT_TYPE):
    # Make sure celebs are loaded
    if not celeb_face_encodings and not known_face_encodings:
        # Try to load celebs from directory first
        load_celebs_from_directory()
        
        # If still no celebs, inform the user but handle gracefully
        if not celeb_face_encodings:
            await update.message.reply_text(
                "⚠️ I don't have any celebrity faces to compare with. Please check that the celebs directory contains images.", 
                reply_markup=reply_markup
            )
            return ConversationHandler.END
    
    # Get the image
    if 'last_uploaded_image' in context.user_data:
        image_path = context.user_data.pop('last_uploaded_image')
    else:
        image_path = await save_telegram_image(update)

    image = face_recognition.load_image_file(image_path)
    encodings = face_recognition.face_encodings(image)

    if len(encodings) != 1:
        await update.message.reply_text("❌ Please send an image with exactly ONE face.")
        os.remove(image_path)
        return ConversationHandler.END

    encoding = encodings[0]
    
    # Combine user-uploaded faces and celebs directory faces
    all_encodings = known_face_encodings + celeb_face_encodings
    all_names = known_face_names + celeb_face_names
    all_paths = [path for _, path in face_name_map] + celeb_image_paths
    
    face_distances = face_recognition.face_distance(all_encodings, encoding)

    if not face_distances.any():
        await update.message.reply_text("😬 Something went wrong while comparing faces.")
        os.remove(image_path)
        return ConversationHandler.END

    # Get the top 3 matches (or fewer if not enough faces)
    num_matches = min(3, len(face_distances))
    top_indices = np.argsort(face_distances)[:num_matches]
    
    results = []
    for idx in top_indices:
        match_name = all_names[idx]
        similarity = 1 - face_distances[idx]
        similarity_percent = similarity * 100
        match_path = all_paths[idx] if idx < len(all_paths) else None
        
        results.append({
            "name": match_name, 
            "similarity": similarity, 
            "percent": similarity_percent,
            "path": match_path
        })
    
    # Create message with top matches
    message = "🔍 *Top face matches:*\n\n"
    for i, match in enumerate(results):
        message += f"{i+1}. *{match['name']}* - `{match['percent']:.1f}%`\n"
    
    await update.message.reply_text(message, parse_mode="Markdown")
    
    # Send the best match image if available
    best_match = results[0]
    if best_match["path"] and os.path.exists(best_match["path"]):
        try:
            with open(best_match["path"], "rb") as photo:
                await update.message.reply_photo(
                    photo=photo, 
                    caption=f"🏆 Best match: *{best_match['name']}* with `{best_match['percent']:.1f}%` similarity", 
                    parse_mode="Markdown",
                    reply_markup=reply_markup
                )
        except Exception as e:
            await update.message.reply_text(f"⚠️ Could not send image: {e}", reply_markup=reply_markup)
    else:
        await update.message.reply_text("", reply_markup=reply_markup)

    os.remove(image_path)
    return ConversationHandler.END


async def handle_unexpected_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    # Save the image like normal
    image_path = await save_telegram_image(update)

    # Store it in user_data so we can reuse it later
    context.user_data['last_uploaded_image'] = image_path

    await update.message.reply_text(
        "📸 I got your photo!\nNow please select an action like *Add face*, *Recognize faces*, or *Similar faces*",
        parse_mode="Markdown",
        reply_markup=reply_markup
    )
async def handle_unexpected_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_text = update.message.text.strip().lower()

    # Try to match text to known actions
    valid_actions = {
        "add face": "Add face",
        "recognize faces": "Recognize faces",
        "reset faces": "Reset faces",
        "map": "Map",
        "list celebs": "List celebs",
        "similar faces": "Similar faces",
        "instructions": "Instructions",
        "similarity guess": "Similarity guess"  # ← make sure this is included
    }

    matched = valid_actions.get(user_text)
    if matched:
        # Create a fake message with the corrected text
        class FakeMessage:
            def __init__(self, text, original):
                self.text = text
                self.chat = original.chat
                self.from_user = original.from_user
                self.reply_text = original.reply_text
                self.reply_photo = original.reply_photo
                self.reply_media_group = original.reply_media_group  # 👈 add this
                self.photo = original.photo
                self.document = original.document


        fake_update = Update(update.update_id, message=FakeMessage(matched, update.message))
        return await handle_buttons(fake_update, context)

    # If no match, suggest using a button
    await update.message.reply_text(
        "🤖 I didn’t understand that. Please choose an option using the buttons below 👇",
        reply_markup=reply_markup
    )
    return



# === Start Similarity Game ===
async def start_similarity_game(update: Update, context: ContextTypes.DEFAULT_TYPE):
    # Combine known faces
    all_faces = face_name_map + list(zip(celeb_face_names, celeb_image_paths))
    if len(all_faces) < 2:
        await update.message.reply_text("❌ Not enough faces to play. Add more first.", reply_markup=reply_markup)
        return

    # Pick 2 random face images
    selected = random.sample(all_faces, 2)
    name1, path1 = selected[0]
    name2, path2 = selected[1]

    # Load encodings
    encoding1 = face_recognition.face_encodings(face_recognition.load_image_file(path1))[0]
    encoding2 = face_recognition.face_encodings(face_recognition.load_image_file(path2))[0]

    # Compute similarity
    distance = np.linalg.norm(encoding1 - encoding2)
    similarity = (1 - distance) * 100  # Convert to percentage
    similarity = round(similarity, 1)

    # Save to user_data
    context.user_data['similarity_game'] = {
        'similarity': similarity,
        'images': [path1, path2]
    }

    # Send both images
    media_group = [
        InputMediaPhoto(open(path1, 'rb'), caption=""),
        InputMediaPhoto(open(path2, 'rb'), caption="")
    ]
    await update.message.reply_media_group(media_group)
    await update.message.reply_text("🎯 How similar are these two faces? Guess the percentage (0–100)")

# === Handle Guess ===
async def handle_similarity_guess(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if 'similarity_game' not in context.user_data:
        await update.message.reply_text("ℹ️ Start a similarity game first by tapping *Play similarity*.", parse_mode="Markdown", reply_markup=reply_markup)
        return

    try:
        guess = float(update.message.text.strip())
    except ValueError:
        await update.message.reply_text("❌ Please enter a number between 0 and 100.")
        return

    real_value = context.user_data['similarity_game']['similarity']
    diff = abs(real_value - guess)

    if diff <= 1:
        await update.message.reply_text(f"🎉 Spot on! The actual similarity was {real_value:.1f}%", reply_markup=reply_markup)
        del context.user_data['similarity_game']
    elif guess < real_value:
        await update.message.reply_text("🔼 Too low! Try a higher number.")
    else:
        await update.message.reply_text("🔽 Too high! Try a lower number.")


# === Main entry point ===
def main():
    app = ApplicationBuilder().token(TOKEN).build()

    # Define how the conversation flows
    conv_handler = ConversationHandler(
    entry_points=[
        MessageHandler(filters.TEXT & filters.Regex("^(Add face|Recognize faces|Reset faces|Map|List celebs|Similar faces|Instructions)$"), handle_buttons)
    ],
    states={
        ASK_IMAGE: [
            MessageHandler(filters.PHOTO | filters.Document.IMAGE, add_face_step_1),
            MessageHandler(filters.TEXT, handle_buttons),  # <- allow buttons here
        ],
        ASK_NAME: [
            MessageHandler(filters.TEXT & ~filters.COMMAND, add_face_step_2),
            MessageHandler(filters.TEXT, handle_buttons),  # <- allow fallback during naming
        ],
        RECOGNIZE_IMAGE: [
            MessageHandler(filters.PHOTO | filters.Document.IMAGE, recognize_faces),
            MessageHandler(filters.TEXT, handle_buttons),  # <- allow typed buttons like "List celebs"
        ],
        LOOKALIKE_IMAGE: [
            MessageHandler(filters.PHOTO | filters.Document.IMAGE, handle_lookalike),
            MessageHandler(filters.TEXT, handle_buttons),  # <- same here
        ],
    },
    fallbacks=[CommandHandler("start", start)],
)
    app.add_handler(CommandHandler("start", start))
    app.add_handler(conv_handler)

    # Specific handlers FIRST
    app.add_handler(MessageHandler(filters.Regex(r"^\s*[0-9]+(\.[0-9]+)?\s*$"), handle_similarity_guess))
    app.add_handler(MessageHandler(filters.TEXT & filters.Regex("^(Similarity guess)$"), start_similarity_game))

    # Fallbacks LAST
    app.add_handler(MessageHandler(filters.PHOTO | filters.Document.IMAGE, handle_unexpected_photo))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_unexpected_text))  # <== LAST!


    # Load celebs on startup
    print("🤖 Loading celebs from directory...")
    if load_celebs_from_directory():
        print(f"✅ Loaded {len(celeb_face_names)} celebs from directory")
    else:
        print("⚠️ No celebs loaded from directory")

    print("🤖 Bot is running... Press Ctrl+C to stop.")
    app.run_polling()

# === Launch the bot ===
if __name__ == "__main__":
    main()