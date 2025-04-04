from telegram import Update, ReplyKeyboardMarkup
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, ContextTypes, filters
from dotenv import load_dotenv
import os

# Load your token from the .env file
load_dotenv()
TOKEN = os.getenv("TELEGRAM_TOKEN")

# Define the buttons
keyboard_buttons = [["Hello", "World"], ["Telegram", "Bot"]]
reply_markup = ReplyKeyboardMarkup(keyboard_buttons, resize_keyboard=True)

# Start command
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Welcome! Choose a button below:", 
        reply_markup=reply_markup
    )

# Echo the button pressed
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text
    if text in ["Hello", "World", "Telegram", "Bot"]:
        await update.message.reply_text(text.lower())
    else:
        await update.message.reply_text("Please choose a button.", reply_markup=reply_markup)

# Run the bot
def main():
    app = ApplicationBuilder().token(TOKEN).build()

    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    print("Bot is running... Press Ctrl+C to stop.")
    app.run_polling()

if __name__ == "__main__":
    main()

