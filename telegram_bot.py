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

ASK_IMAGE, ASK_NAME, RECOGNIZE_IMAGE, SIMILAR_CELEB = range(4)

known_face_encodings = []
known_face_names = []
user_face_encoding = {}
celeb_encodings = {}
celeb_images = {}

keyboard = [
    [KeyboardButton("Add face")],
    [KeyboardButton("Recognize faces")],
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
    os.remove(image_path)
    await update.message.reply_text("Great. What’s the name of the person in this image?")
    return ASK_NAME

async def add_face_step_2(update: Update, context: ContextTypes.DEFAULT_TYPE):
    name = update.message.text
    user_id = update.message.from_user.id
    if user_id in user_face_encoding:
        known_face_encodings.append(user_face_encoding[user_id])
        known_face_names.append(name)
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
        await update.message.reply_text("🤷 I don’t recognize anyone in this image.")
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
    for celeb_name in os.listdir(root):
        celeb_folder = os.path.join(root, celeb_name)
        if not os.path.isdir(celeb_folder):
            continue
        celeb_encodings[celeb_name] = []
        for img_file in os.listdir(celeb_folder):
            img_path = os.path.join(celeb_folder, img_file)
            image = face_recognition.load_image_file(img_path)
            encodings = face_recognition.face_encodings(image)
            if encodings:
                celeb_encodings[celeb_name].append(encodings[0])
                if celeb_name not in celeb_images:
                    celeb_images[celeb_name] = img_path

def main():
    load_celeb_encodings()
    app = ApplicationBuilder().token(TOKEN).build()
    conv_handler = ConversationHandler(
        entry_points=[
            MessageHandler(filters.TEXT & filters.Regex("^(Add face|Recognize faces|Reset faces|Similar celebs)$"), handle_buttons)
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
