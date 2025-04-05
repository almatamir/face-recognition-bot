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

load_dotenv()
TOKEN = os.getenv("TELEGRAM_TOKEN")

# Conversation states
ASK_IMAGE, ASK_NAME, RECOGNIZE_IMAGE = range(3)

# In-memory storage for faces
known_face_encodings = []
known_face_names = []

# Temporary storage while adding face
user_face_encoding = {}

# Bot keyboard
keyboard = [
    [KeyboardButton("Add face")],
    [KeyboardButton("Recognize faces")],
    [KeyboardButton("Reset faces")]
]
reply_markup = ReplyKeyboardMarkup(keyboard, resize_keyboard=True)

# Start command
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("What do you want to do?", reply_markup=reply_markup)

# Handle button presses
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

    return ConversationHandler.END

# Step 1: Receive face image
async def add_face_step_1(update: Update, context: ContextTypes.DEFAULT_TYPE):
    image_path = await save_telegram_image(update)
    print(f"[ADD FACE] Received image: {image_path}")

    image = face_recognition.load_image_file(image_path)
    encodings = face_recognition.face_encodings(image)

    if len(encodings) != 1:
        os.remove(image_path)
        await update.message.reply_text("❌ Please upload an image with exactly ONE face.")
        return ASK_IMAGE

    user_id = update.message.from_user.id
    user_face_encoding[user_id] = encodings[0]
    os.remove(image_path)

    await update.message.reply_text("Great. What’s the name of the person in this image?")
    return ASK_NAME

# Step 2: Receive name
async def add_face_step_2(update: Update, context: ContextTypes.DEFAULT_TYPE):
    name = update.message.text
    user_id = update.message.from_user.id

    if user_id in user_face_encoding:
        known_face_encodings.append(user_face_encoding[user_id])
        known_face_names.append(name)
        del user_face_encoding[user_id]

    await update.message.reply_text("👍 Great. I will now remember this face.", reply_markup=reply_markup)
    return ConversationHandler.END

# Recognize faces in uploaded image
async def recognize_faces(update: Update, context: ContextTypes.DEFAULT_TYPE):
    print("[RECOGNIZE] Waiting for image...")

    if not known_face_encodings:
        await update.message.reply_text("I don't know any faces yet. Add some first!")
        return ConversationHandler.END

    image_path = await save_telegram_image(update)
    print(f"[RECOGNIZE] Received image: {image_path}")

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
        await update.message.reply_text("🤷 I don’t recognize anyone in this image.")
    else:
        annotated_path = annotate_faces(image_path, face_locations, names)
        await update.message.reply_photo(photo=open(annotated_path, 'rb'))
        await update.message.reply_text(f"Found {len(names)} faces: {', '.join(names)}")

        os.remove(annotated_path)

    os.remove(image_path)
    await update.message.reply_text("What do you want to do next?", reply_markup=reply_markup)
    return ConversationHandler.END

# Save Telegram photo or document to disk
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

# Annotate faces with names and rectangles
def annotate_faces(image_path, face_locations, names):
    image = Image.open(image_path)
    draw = ImageDraw.Draw(image)

    for (top, right, bottom, left), name in zip(face_locations, names):
        draw.rectangle(((left, top), (right, bottom)), outline="blue", width=2)
        draw.text((left + 5, bottom + 5), name, fill="blue")

    output_path = f"temp/annotated_{uuid.uuid4()}.jpg"
    image.save(output_path)
    return output_path

# Run the bot
def main():
    app = ApplicationBuilder().token(TOKEN).build()

    conv_handler = ConversationHandler(
        entry_points=[
            MessageHandler(filters.TEXT & filters.Regex("^(Add face|Recognize faces|Reset faces)$"), handle_buttons)
        ],
        states={
            ASK_IMAGE: [MessageHandler(filters.PHOTO | filters.Document.IMAGE, add_face_step_1)],
            ASK_NAME: [MessageHandler(filters.TEXT & ~filters.COMMAND, add_face_step_2)],
            RECOGNIZE_IMAGE: [MessageHandler(filters.PHOTO | filters.Document.IMAGE, recognize_faces)],
        },
        fallbacks=[CommandHandler("start", start)],
    )

    app.add_handler(CommandHandler("start", start))
    app.add_handler(conv_handler)

    print("🤖 Bot is running... Press Ctrl+C to stop.")
    app.run_polling()

if __name__ == "__main__":
    main()
