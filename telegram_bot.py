from telegram import Update, ReplyKeyboardMarkup, KeyboardButton
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes, ConversationHandler
import os
import subprocess
import face_recognition
import numpy as np
import pickle

# Global storage for face data
known_face_encodings = []
known_face_names = []
celeb_encodings = {}
celeb_images = {}
known_face_paths = []  # New list to store paths to saved face images

# File paths for persistent storage
ENCODINGS_FILE = "face_encodings.pkl"
NAMES_FILE = "face_names.pkl"
PHOTO_NAME = 0
NAME_INPUT = 1
PHOTO_RECOGNITION = 2

# Define keyboard
keyboard = [
    [KeyboardButton("Add face")],
    [KeyboardButton("Recognize faces")],
    [KeyboardButton("Reset faces")],
    [KeyboardButton("Map")]
]
reply_markup = ReplyKeyboardMarkup(keyboard, resize_keyboard=True)

def load_celeb_encodings():
    """Load celebrity encodings if available"""
    global celeb_encodings, celeb_images
    
    celebs_dir = "celebs"
    if not os.path.exists(celebs_dir):
        print("No celebrity directory found.")
        return
        
    for celeb in os.listdir(celebs_dir):
        celeb_dir = os.path.join(celebs_dir, celeb)
        if os.path.isdir(celeb_dir):
            celeb_encodings[celeb] = []
            celeb_images[celeb] = []
            
            # Look for pre-computed encodings
            encoding_file = os.path.join(celeb_dir, "encodings.pkl")
            if os.path.exists(encoding_file):
                try:
                    with open(encoding_file, 'rb') as f:
                        celeb_encodings[celeb] = pickle.load(f)
                    print(f"Loaded {len(celeb_encodings[celeb])} encodings for {celeb}")
                except Exception as e:
                    print(f"Error loading encodings for {celeb}: {e}")

# File paths for persistent storage
ENCODINGS_FILE = "face_encodings.pkl"
NAMES_FILE = "face_names.pkl"
PATHS_FILE = "face_paths.pkl"  # New file

def load_face_data():
    """Load face encodings and names from disk if available."""
    global known_face_encodings, known_face_names, known_face_paths
    
    try:
        if os.path.exists(ENCODINGS_FILE) and os.path.exists(NAMES_FILE):
            with open(ENCODINGS_FILE, 'rb') as f:
                known_face_encodings = pickle.load(f)
            
            with open(NAMES_FILE, 'rb') as f:
                known_face_names = pickle.load(f)
            
            if os.path.exists(PATHS_FILE):
                with open(PATHS_FILE, 'rb') as f:
                    known_face_paths = pickle.load(f)
            else:
                # Initialize with placeholders for backward compatibility
                known_face_paths = [""] * len(known_face_names)
            
            print(f"Loaded {len(known_face_names)} faces from storage.")
            return True
    except Exception as e:
        print(f"Error loading face data: {e}")
        # Initialize empty lists if loading fails
        known_face_encodings = []
        known_face_names = []
        known_face_paths = []
    
    return False

def save_face_data():
    """Save current face encodings and names to disk."""
    try:
        with open(ENCODINGS_FILE, 'wb') as f:
            pickle.dump(known_face_encodings, f)
        
        with open(NAMES_FILE, 'wb') as f:
            pickle.dump(known_face_names, f)
        
        with open(PATHS_FILE, 'wb') as f:
            pickle.dump(known_face_paths, f)
        
        print(f"Saved {len(known_face_names)} faces to storage.")
        return True
    except Exception as e:
        print(f"Error saving face data: {e}")
        return False

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("What do you want to do?", reply_markup=reply_markup)

async def handle_buttons(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text
    
    if text == "Map":
        # Send immediate feedback
        message = await update.message.reply_text("🔄 Generating cell map... This may take a moment.")
        
        # Run the mapping script
        subprocess.run(["python3", "plot_face_map.py"])
        
        if os.path.exists("map.png"):
            # Edit the previous message to indicate success
            await message.edit_text("✅ Map generated successfully!")
            
            # Send the map image
            with open("map.png", "rb") as photo:
                await update.message.reply_photo(photo=photo, caption="Here's your cell similarity map")
        else:
            await message.edit_text("❌ No face encodings were loaded. Please add some faces first.")
        
        # Return to main menu
        await update.message.reply_text("What would you like to do next?", reply_markup=reply_markup)
        return ConversationHandler.END
        
    elif text == "Add face":
        await update.message.reply_text("📸 Please upload an image with a single face/cell.", reply_markup=None)
        return PHOTO_NAME
        
    elif text == "Recognize faces":
        await update.message.reply_text("📸 Upload an image with at least one face/cell and I will recognize it.", reply_markup=None)
        return PHOTO_RECOGNITION
        
    elif text == "Reset faces":
        # Clear the face data
        known_face_encodings.clear()
        known_face_names.clear()
        save_face_data()
        
        await update.message.reply_text("✅ All known faces/cells have been reset.", reply_markup=reply_markup)
        
    return ConversationHandler.END

async def photo_name_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle photo upload for adding a face"""
    # Send immediate feedback
    await update.message.reply_text("🔄 Processing your image...")
    
    # Save the photo
    photo_file = await update.message.photo[-1].get_file()
    photo_path = f"temp_photo_{update.message.from_user.id}.jpg"
    await photo_file.download_to_drive(photo_path)
    
    # Verify the image contains a face
    image = face_recognition.load_image_file(photo_path)
    face_locations = face_recognition.face_locations(image)
    
    if not face_locations:
        # No face detected
        os.remove(photo_path)
        await update.message.reply_text("❌ No face/cell detected in the image. Please try with a clearer image.")
        await update.message.reply_text("What would you like to do next?", reply_markup=reply_markup)
        return ConversationHandler.END
    
    # Store the photo path in context for later use
    context.user_data['photo_path'] = photo_path
    
    # Ask for a name
    await update.message.reply_text("✅ Face/cell detected! Please provide a name or label for this face/cell:")
    return PHOTO_NAME + 1

async def save_name_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Save the name provided for the face"""
    name = update.message.text
    photo_path = context.user_data.get('photo_path')
    
    # Send immediate feedback
    await update.message.reply_text(f"🔄 Saving face/cell with name: '{name}'...")
    
    if not photo_path or not os.path.exists(photo_path):
        await update.message.reply_text("❌ Error: No photo found.")
        await update.message.reply_text("What would you like to do next?", reply_markup=reply_markup)
        return ConversationHandler.END
    
    # Process the face with the name
    result = process_and_save_face(photo_path, name)
    
    # Clean up
    if os.path.exists(photo_path):
        os.remove(photo_path)
    
    if result:
        await update.message.reply_text(f"✅ Added face/cell for '{name}' successfully!")
    else:
        await update.message.reply_text("❌ Failed to process face/cell. Please try with a clearer image.")
    
    # Return to main menu
    await update.message.reply_text("What would you like to do next?", reply_markup=reply_markup)
    return ConversationHandler.END

async def photo_recognition_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle photo upload for recognition"""
    # Send immediate feedback
    await update.message.reply_text("🔄 Analyzing image for known faces/cells...")
    
    # Save the photo
    photo_file = await update.message.photo[-1].get_file()
    photo_path = f"temp_recog_{update.message.from_user.id}.jpg"
    await photo_file.download_to_drive(photo_path)
    
    # Process for recognition
    results = recognize_faces(photo_path)
    
    # Clean up
    if os.path.exists(photo_path):
        os.remove(photo_path)
    
    if results:
        await update.message.reply_text(f"✅ Recognized: {', '.join(results)}")
    else:
        await update.message.reply_text("❓ No known faces/cells detected in this image.")
    
    # Return to main menu
    await update.message.reply_text("What would you like to do next?", reply_markup=reply_markup)
    return ConversationHandler.END

def process_and_save_face(photo_path, name):
    """
    Process the face in the photo and save it with the given name.
    Returns True if successful, False otherwise.
    """
    try:
        image = face_recognition.load_image_file(photo_path)
        face_locations = face_recognition.face_locations(image)
        
        if not face_locations:
            return False
            
        face_encoding = face_recognition.face_encodings(image, face_locations)[0]
        
        # Save to storage
        known_face_encodings.append(face_encoding)
        known_face_names.append(name)
        
        # Save the face image to disk
        face_image_dir = "face_images"
        os.makedirs(face_image_dir, exist_ok=True)
        
        # Get face image
        top, right, bottom, left = face_locations[0]
        face_image = image[top:bottom, left:right]
        
        # Save as PNG with name as filename
        safe_name = "".join(c for c in name if c.isalnum() or c in "._- ").replace(" ", "_")
        image_path = os.path.join(face_image_dir, f"{safe_name}.png")
        
        from PIL import Image
        pil_image = Image.fromarray(face_image)
        pil_image.save(image_path)
        
        # Save face paths along with encodings and names
        known_face_paths.append(image_path)
        
        # Save to disk for persistence
        save_face_data()
        
        return True
    except Exception as e:
        print(f"Error processing face: {e}")
        return False

def recognize_faces(photo_path):
    """
    Recognize faces in the given photo.
    Returns a list of recognized names.
    """
    try:
        if not known_face_encodings:
            return []
            
        image = face_recognition.load_image_file(photo_path)
        face_locations = face_recognition.face_locations(image)
        face_encodings = face_recognition.face_encodings(image, face_locations)
        
        recognized_names = []
        
        for face_encoding in face_encodings:
            # Compare with known faces
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=0.6)
            
            if True in matches:
                # Find the first match
                match_index = matches.index(True)
                name = known_face_names[match_index]
                recognized_names.append(name)
        
        return recognized_names
    except Exception as e:
        print(f"Error recognizing faces: {e}")
        return []

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    
    # Load existing face data
    load_face_data()
    
    # Load celebrity encodings if needed
    load_celeb_encodings()
    
    TOKEN = os.getenv("TELEGRAM_TOKEN")
    app = ApplicationBuilder().token(TOKEN).build()
    
    # Add conversation handler
    conv_handler = ConversationHandler(
        entry_points=[
            CommandHandler("start", start),
            MessageHandler(filters.TEXT, handle_buttons)
        ],
        states={  # The comma might be missing after this line
            PHOTO_NAME: [MessageHandler(filters.PHOTO, photo_name_handler)],
            PHOTO_NAME + 1: [MessageHandler(filters.TEXT & ~filters.COMMAND, save_name_handler)],
            PHOTO_RECOGNITION: [MessageHandler(filters.PHOTO, photo_recognition_handler)]
        },  # Make sure there's a comma here
        fallbacks=[CommandHandler("start", start)]
    )
    
    app.add_handler(conv_handler)
    
    print("🤖 Bot is running... Press Ctrl+C to stop.")
    app.run_polling()