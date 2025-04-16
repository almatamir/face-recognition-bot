# === Imports ===
# Core functionality and face/image processing
import os
import uuid
import shutil
import numpy as np
import face_recognition
from PIL import Image, ImageDraw
from dotenv import load_dotenv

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

# === Custom Keyboard Buttons ===
keyboard = [
    [KeyboardButton("Add face")],
    [KeyboardButton("Recognize faces")],
    [KeyboardButton("Reset faces")],
    [KeyboardButton("Map")],
    [KeyboardButton("List celebs")],
    [KeyboardButton("Who is this most like?")],
    [KeyboardButton("Instructions")]
]
reply_markup = ReplyKeyboardMarkup(keyboard, resize_keyboard=True)

# === /start command ===
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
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
        if not known_face_encodings:
            await update.message.reply_text("⚠️ I don't know any faces yet. Add some first!", reply_markup=reply_markup)
            return ConversationHandler.END

        if 'last_uploaded_image' in context.user_data:
            return await recognize_faces(update, context)
        else:
            await update.message.reply_text("🕵️‍♂️ Send me an image and I'll try to recognize who's in it.")
            return RECOGNIZE_IMAGE

    elif text == "Who is this most like?":
        if not known_face_encodings:
            await update.message.reply_text("🤔 I don't know any celebs yet! Add some first.")
            return ConversationHandler.END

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

        await update.message.reply_text("✅ All saved faces and images have been completely cleared.", reply_markup=reply_markup)
        return ConversationHandler.END

    # 5. Generate face similarity map
    elif text == "Map":
        if len(face_name_map) == 0:
            await update.message.reply_text("❗ You haven't added any faces yet.", parse_mode="Markdown", reply_markup=reply_markup)
            return ConversationHandler.END
        if len(face_name_map) < 2:
            #await update.message.reply_text("📸 Add at least 2 named images to create a map.", "✨ Tip: The more faces you add, the more accurate and meaningful the map becomes!", parse_mode="Markdown", reply_markup=reply_markup)
            await update.message.reply_text(
                "📸 Add at least 2 named images to create a map.\n\n"
                "✨ Tip: The more faces you add, the more accurate and meaningful the map becomes!",
                parse_mode="Markdown",
                reply_markup=reply_markup
            )

            return ConversationHandler.END

        # Write image paths for TSNE mapping
        os.makedirs("temp", exist_ok=True)
        with open("temp/image_paths.txt", "w") as f:
            for name, path in face_name_map:
                f.write(f"{name}|{path}\n")

        if os.path.exists("map.png"):
            os.remove("map.png")

        await update.message.reply_text("🧠 Creating your face map... hang tight! 🗺️")

        try:
            from plot_face_map import load_user_uploaded_faces, plot_faces_tsne
            encs, imgs, labels = load_user_uploaded_faces()
            if len(encs) > 1:
                plot_faces_tsne(encs, imgs, labels)
                await update.message.reply_photo(photo=open("map.png", "rb"))
                await update.message.reply_text("✅ Here's your face similarity map!")
            else:
                await update.message.reply_text("🚫 Not enough faces to generate a map.", reply_markup=reply_markup)
        except Exception as e:
            await update.message.reply_text(f"⚠️ Oops, something went wrong: {e}", reply_markup=reply_markup)

        return ConversationHandler.END

    # 6. List all saved celeb names
    elif text == "List celebs":
        if not known_face_names:
            await update.message.reply_text("😢 You haven't added any celebs yet.", reply_markup=reply_markup)
        else:
            names = ", ".join(known_face_names)
            count = len(known_face_names)
            await update.message.reply_text(f"🌟 I have {count} celebs:\n{names}\n", reply_markup=reply_markup)
        return ConversationHandler.END
    
    elif text == "Instructions":
        await update.message.reply_text(
                        """🧠 *What I Can Do*:

            📸 *Add face* — Upload a photo with one face and give it a name so I can remember it.

            🕵️ *Recognize faces* — Upload a group photo and I’ll label any faces I recognize.

            👯 *Who is this most like?* — Upload a face and I’ll tell you which saved celeb you most look like.

            🗺️ *Map* — Creates a similarity map of all added faces (better with 3+).

            📋 *List celebs* — Shows you who I currently know.

            🧹 *Reset faces* — Clears all saved faces.

            📖 *Instructions* — You’re reading them 😉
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
    if not known_face_encodings:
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
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=0.6)
        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)

        if any(matches):
            best_match_index = np.argmin(face_distances)
            matched_name = known_face_names[best_match_index]
            names.append(matched_name)
        else:
            names.append("Unknown")

    if all(n == "Unknown" for n in names):
        await update.message.reply_text("🤷 I don’t recognize anyone in this image.", reply_markup=reply_markup)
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
    for (top, right, bottom, left), name in zip(face_locations, names):
        draw.rectangle(((left, top), (right, bottom)), outline="blue", width=2)
        draw.text((left + 5, bottom + 5), name, fill="blue")
    output_path = f"temp/annotated_{uuid.uuid4()}.jpg"
    image.save(output_path)
    return output_path

# === Find best lookalike face ===
async def handle_lookalike(update: Update, context: ContextTypes.DEFAULT_TYPE):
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
    face_distances = face_recognition.face_distance(known_face_encodings, encoding)

    if not face_distances.any():
        await update.message.reply_text("😬 Something went wrong while comparing faces.")
        os.remove(image_path)
        return ConversationHandler.END

    best_match_index = np.argmin(face_distances)
    best_match_name = known_face_names[best_match_index]
    similarity = 1 - face_distances[best_match_index]
    similarity_percent = similarity * 100

    await update.message.reply_text(
        f"🧐 You most resemble *{best_match_name}* with a similarity of `{similarity_percent:.1f}%`",
        parse_mode="Markdown",
        reply_markup=reply_markup
    )

    # Try to send matching face image
    match_path = None
    for name, path in reversed(face_name_map):
        if name == best_match_name:
            match_path = path
            break

    if match_path and os.path.exists(match_path):
        try:
            with open(match_path, "rb") as photo:
                await update.message.reply_photo(photo=photo, caption=f"🧠 Matched with: *{best_match_name}*", parse_mode="Markdown")
        except Exception as e:
            await update.message.reply_text(f"⚠️ Could not send image: {e}", reply_markup=reply_markup)

    os.remove(image_path)
    return ConversationHandler.END


async def handle_unexpected_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    # Save the image like normal
    image_path = await save_telegram_image(update)

    # Store it in user_data so we can reuse it later
    context.user_data['last_uploaded_image'] = image_path

    await update.message.reply_text(
        "📸 I got your photo!\nNow please select an action like *Add face*, *Recognize faces*, or *Who is this most like?*",
        parse_mode="Markdown",
        reply_markup=reply_markup
    )

async def handle_unexpected_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🧭 Please use the buttons to tell me what to do.\nOptions like *Instructions*, *Add face*, *Recognize faces*, or *Map* are just a tap away 👇",
        parse_mode="Markdown",
        reply_markup=reply_markup
    )


# === Main entry point ===
def main():
    app = ApplicationBuilder().token(TOKEN).build()

    # Define how the conversation flows
    conv_handler = ConversationHandler(
        entry_points=[
            MessageHandler(filters.TEXT & filters.Regex("^(Add face|Recognize faces|Reset faces|Map|List celebs|Who is this most like\\?|Instructions)$"), handle_buttons)
        ],
        states={
            ASK_IMAGE: [MessageHandler(filters.PHOTO | filters.Document.IMAGE, add_face_step_1)],
            ASK_NAME: [MessageHandler(filters.TEXT & ~filters.COMMAND, add_face_step_2)],
            RECOGNIZE_IMAGE: [MessageHandler(filters.PHOTO | filters.Document.IMAGE, recognize_faces)],
            LOOKALIKE_IMAGE: [MessageHandler(filters.PHOTO | filters.Document.IMAGE, handle_lookalike)],
        },
        fallbacks=[CommandHandler("start", start)],
    )

    app.add_handler(CommandHandler("start", start))
    app.add_handler(conv_handler)
    app.add_handler(MessageHandler(filters.PHOTO | filters.Document.IMAGE, handle_unexpected_photo))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_unexpected_text))

    print("🤖 Bot is running... Press Ctrl+C to stop.")
    app.run_polling()

# === Launch the bot ===
if __name__ == "__main__":
    main()
