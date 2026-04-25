# Face Recognition Bot 🤖

A Telegram bot that uses real-time face recognition to identify, compare, and match faces — including a built-in celebrity lookalike feature and a similarity guessing game.

## Features

| Button | Description |
|---|---|
| **Add face** | Upload a photo with one face and give it a name so the bot remembers it |
| **Recognize faces** | Upload a group photo — the bot labels every face it knows |
| **Similar faces** | Upload a face and find your closest celebrity lookalike |
| **Similarity guess** | The bot shows two celebrity photos and you guess how similar they are |
| **Map** | Generates a 2-D face-similarity map of all stored faces |
| **List celebs** | Shows all faces you've uploaded so far |
| **Reset faces** | Clears all saved faces and temporary files |
| **Instructions** | In-bot help |

## Project Structure

```
face-recognition-bot/
├── telegram_bot.py          # Main bot logic and conversation handlers
├── face_recognition_check.py # Standalone face similarity utility
├── plot_face_map.py          # 2-D face similarity map generator
├── celebs/                   # Celebrity image library (subdirs = categories)
├── temp/                     # Runtime temp images (auto-created)
├── requirements.txt
└── .env                      # TELEGRAM_TOKEN (not committed)
```

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/almatamir/face-recognition-bot.git
cd face-recognition-bot
```

### 2. Install dependencies

> Requires Python 3.9+ and [dlib](http://dlib.net/) (see note below)

```bash
pip install -r requirements.txt
```

**dlib / CMake note:** `dlib` requires CMake and a C++ compiler. On macOS:

```bash
brew install cmake
pip install dlib
```

### 3. Configure the bot token

Create a `.env` file in the project root:

```
TELEGRAM_TOKEN=your_telegram_bot_token_here
```

Get a token from [@BotFather](https://t.me/BotFather) on Telegram.

### 4. Add celebrity images (optional)

Put celebrity photos inside the `celebs/` directory, one subdirectory per person:

```
celebs/
├── leonardo_dicaprio/
│   ├── photo1.jpg
│   └── photo2.jpg
└── taylor_swift/
    └── photo1.jpg
```

Each image should contain exactly **one** face.

### 5. Run the bot

```bash
python telegram_bot.py
```

## How It Works

- **Face encoding** — uses the `face_recognition` library (built on dlib) to compute a 128-dimensional embedding for each face.
- **Matching** — compares embeddings with Euclidean distance; the closest match wins.
- **Similarity map** — reduces all face embeddings to 2-D with t-SNE/PCA (via `plot_face_map.py`) and renders a PNG.
- **Celebrity lookalike** — compares your uploaded face against every face in the `celebs/` directory and returns the top 3 closest matches with similarity percentages.

## Dependencies

Key packages (see `requirements.txt` for pinned versions):

- `face-recognition` — face detection and encoding
- `python-telegram-bot` — Telegram Bot API wrapper
- `Pillow` — image annotation
- `scikit-learn` — dimensionality reduction for the face map
- `python-dotenv` — environment variable loading

## License

MIT
