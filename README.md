<div align="center">
  <img src="https://i.ibb.co/p6PGPVGD/file-660.jpg" alt="3-in-One AI Bot Logo" width="160" />

  # 3-in-One AI Bot
  **Python Learning Tutor · Personal AI Assistant · Cricket Player ID**

  <p>
    <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+" />
    <img src="https://img.shields.io/badge/Telegram-Bot-26A5E4?style=for-the-badge&logo=telegram&logoColor=white" alt="Telegram Bot" />
    <img src="https://img.shields.io/badge/Google-Gemini%20AI-8E75B2?style=for-the-badge&logo=googlegemini&logoColor=white" alt="Google Gemini AI" />
    <img src="https://img.shields.io/badge/OpenCV-Face%20ID-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV" />
    <img src="https://img.shields.io/badge/scikit--learn-ML%20Classifier-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  </p>
</div>

An intelligent, multi-user Telegram chatbot built with Python, Google Gemini, OpenCV, and scikit-learn. It combines three workflows in a single interactive chat interface:

1. **Personal AI Assistant & Everyday Automation** — context-aware Q&A, to-do lists, timed reminders, quick notes, text summarization, and a safe calculator.
2. **Indian Cricket Player Face Identification & AI Analytics** — OpenCV face detection, SFace deep learning facial feature extraction, a trained scikit-learn classifier, and Gemini multimodal AI analytics (with unknown-face rejection).
3. **Python Learning Tutor & Universal Document Analyzer** — concept explanations, Python 3 code generation, interactive quizzes, and AI analysis of Word, Excel, PowerPoint, PDF, Jupyter notebook, SQLite, archive, code, image, and audio files.

The codebase is modular and lightweight so it is easy to read, test, extend, and run locally or on a Linux server.

---

## Screenshots

<div align="center">
  <table>
    <tr>
      <td align="center">
        <img src="https://i.ibb.co/HvxTdhR/file-657.jpg" alt="Bot Screenshot 1" width="320" />
      </td>
      <td align="center">
        <img src="https://i.ibb.co/C32TX5wq/file-655.jpg" alt="Bot Screenshot 2" width="320" />
      </td>
    </tr>
    <tr>
      <td align="center">
        <img src="https://i.ibb.co/3mfjd6GV/file-661.jpg" alt="Bot Screenshot 3" width="320" />
      </td>
      <td align="center">
        <img src="https://i.ibb.co/wZvYYnbN/file-662.jpg" alt="Bot Screenshot 4" width="320" />
      </td>
    </tr>
  </table>
</div>

---

## Features

### 🏏 Indian Cricket Player Face ID & AI Analytics
- **Face Detection (`/player`)**: Detects faces in uploaded photos or image documents using OpenCV `FaceDetectorYN` (YuNet ONNX), including padded-border and lowered-threshold retries for cropped or angled shots.
- **Deep Feature Extraction**: Extracts L2-normalized 128-D facial embeddings using OpenCV's pretrained `FaceRecognizerSF` (SFace ONNX) deep learning model.
- **Trained ML Classifier (`/players`)**: Identifies trained Indian cricket players using a scikit-learn `LogisticRegression` classifier (`models/player_classifier.joblib`) with calibrated probability and cosine-similarity thresholds.
- **AI Vision & Cricket Analytics**: Combines local ML predictions with Gemini multimodal vision (`analyze_cricket_player_with_ai`) to recognize Indian cricket players across tougher angles/caps or outside the local 10-player training set, and displays **Role**, **Batting/Bowling Style**, and **AI Analytics** directly alongside the annotated bounding-box photo.
- **Unknown Face Handling**: Rejects non-cricket faces as **Unknown Player** when both cosine similarity/classifier probability and AI cricket verification indicate the person does not match.

### 🤖 Personal AI Assistant & Automation
- **General Knowledge & Python Q&A (`/ask` or any message)**: Answers both general knowledge questions and Python debugging/programming questions.
- **Conversation Context (`/reset`)**: Remembers up to 12 recent conversation messages per user in SQLite for natural follow-up questions.
- **To-Do List (`/todo`)**: Add, view, toggle done, delete, and clear completed tasks with interactive inline buttons.
- **Automated Reminders (`/remind`)**: Schedule timed reminders (e.g. `/remind 15m Take a break`, `/remind 1h30m Submit report`) persisted in SQLite and delivered automatically by a background `asyncio` worker.
- **Quick Notes (`/note`)**: Save, list, and delete personal notes with inline buttons.
- **Text Summarizer (`/summarize`)**: Condense long paragraphs, articles, or uploaded files into a summary and bullet points.
- **Safe Math Calculator (`/calc`)**: Evaluates arithmetic and standard `math` expressions (`sqrt`, `sin`, `cos`, `pi`, `round`, etc.) via an AST-whitelisted evaluator (no `eval()`).
- **Workspace Stats (`/stats`)**: Shows open/completed tasks, active reminders, saved notes, conversation context messages, and total usage count.

### 📄 Universal File & Media Analysis
Send files directly (up to **10 MB**) for summarization, code review, or Q&A:
- **Office & Documents**: `.docx`, `.doc`, `.xlsx`, `.xlsm`, `.pptx`, `.odt`, `.ods`, `.odp`, `.rtf`, `.epub`, `.pdf`
- **Code, Data & Archives**: `.py`, `.ipynb`, `.js`, `.ts`, `.json`, `.csv`, `.tsv`, `.yaml`, `.sql`, `.md`, `.txt`, `.log`, `.db`/`.sqlite`/`.sqlite3`, `.zip`
- **Images & Audio**: Photos, image files (`.jpg`, `.png`, `.webp`, `.gif`), voice messages, and audio files

### 🐍 Python Learning & Formatting
- **Learning Tools**: `/topics`, `/explain <concept>`, `/code <task>`, and interactive `/quiz [topic]` with one-time callback tokens.
- **Rich Telegram HTML Formatting**: Converts Markdown outputs into clean Telegram HTML (`<b>`, `<i>`, `<u>`, `<code>`, `<pre><code class="language-...">`, `<blockquote>`) and splits long code blocks safely across messages.
- **Concurrent Multi-User Support**: Configured with `concurrent_updates(True)` and per-user SQLite records.
- **Live Model Management (`/model`)**: Inspects Gemini model metadata live from the API and lets `ADMIN_ID` switch `GEMINI_MODEL` at runtime.

---

## Requirements

- **Python 3.11+** (tested on Python 3.12.3)
- A Telegram bot token from [BotFather](https://t.me/BotFather)
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/)
- Outbound HTTPS access to Telegram and Google Gemini APIs (long polling requires no webhook, domain, or open inbound ports)

---

## Project Structure

```text
python-learning-bot/
├── bot.py                          # Application setup, handlers, and long polling
├── config.py                       # Loads and validates .env configuration
├── requirements.txt                # Python dependencies
├── .env                            # Local secrets (never committed)
├── .env.example                    # Safe environment variable placeholders
├── .gitignore
├── README.md
├── handlers/
│   ├── callbacks.py                # Inline keyboard callback routing
│   ├── commands.py                 # Slash commands, menus, and assistant flows
│   ├── common.py                   # HTML sending, chunking, typing, user logging
│   └── files.py                    # Document, photo, audio, and player ID handlers
├── keyboards/
│   └── menus.py                    # Persistent reply and inline keyboards
├── services/
│   ├── assistant.py                # Safe AST calculator and reminder duration parser
│   ├── database.py                 # SQLite persistence (users, context, todos, notes, reminders)
│   ├── face_engine.py              # OpenCV YuNet face detection, cropping, SFace embeddings, annotation
│   ├── file_extractor.py           # Parsers for .docx, .xlsx, .pptx, .odt, .ipynb, .sqlite, .zip, text
│   ├── formatter.py                # Markdown-to-Telegram-HTML converter and fence-safe splitter
│   ├── gemini.py                   # Gemini text, file, multimodal vision, and model API calls
│   ├── model_settings.py           # Runtime GEMINI_MODEL validation and .env persistence
│   ├── player_classifier.py        # Hybrid ML classifier + Gemini AI analytics pipeline
│   └── reminders.py                # Async background worker for due reminders
├── scripts/
│   └── train_cricket_classifier.py # Dataset downloader, outlier cleaner, CV trainer & calibrator
├── models/
│   ├── player_classifier.joblib    # Trained scikit-learn classifier + thresholds
│   └── pretrained/
│       ├── face_detection_yunet_2023mar.onnx
│       └── face_recognition_sface_2021dec.onnx
├── data/                           # Curated training portraits & unknown validation controls
├── database/                       # Runtime SQLite database (created automatically)
└── tests/
    └── test_services.py            # 42 unit tests
```

---

## Running from Source Code (Local Setup)

### Running an Open-Source Project Locally
Clone the repository from GitHub using Git, install its dependencies, configure your environment variables, and run the bot on your local machine:

1. **Clone the repository and enter the project folder:**
   ```bash
   git clone https://github.com/aayushi0613-jpg/3-in-one-ai-bot.git
   cd 3-in-one-ai-bot
   ```
   *(Or via SSH: `git clone git@github.com:aayushi0613-jpg/3-in-one-ai-bot.git && cd 3-in-one-ai-bot`)*

2. **Create a virtual environment and install dependencies:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
   > On Windows (PowerShell): `.venv\Scripts\Activate.ps1`  
   > If `python3 -m venv` creates a virtual environment without `pip`/`ensurepip` (common on minimal Ubuntu/Debian setups), install with system `pip`:
   > ```bash
   > /usr/bin/pip --python .venv/bin/python install -r requirements.txt
   > ```

3. **Configure the environment (`.env` from `.env.example`):**
   ```bash
   cp .env.example .env
   ```
   Open `.env` and fill in your own credentials:
   ```dotenv
   TELEGRAM_BOT_TOKEN=your_telegram_bot_token
   GEMINI_API_KEY=your_gemini_api_key
   GEMINI_MODEL=gemini-3.5-flash-lite
   BOT_NAME=Python Learning Assistant
   DATABASE_PATH=database/bot.db
   ADMIN_ID=your_telegram_user_id
   ```
   `ADMIN_ID` must be your numeric Telegram user ID (used to authorize runtime model switching in `/model`).

4. **(Optional) Verify OpenCV Zoo ONNX models:**
   The pretrained ONNX models and `models/player_classifier.joblib` are already included in the repository. If `models/pretrained/` is missing:
   ```bash
   mkdir -p models/pretrained
   curl -fL -o models/pretrained/face_detection_yunet_2023mar.onnx \
     https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
   curl -fL -o models/pretrained/face_recognition_sface_2021dec.onnx \
     https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx
   ```

5. **Run the bot locally:**
   ```bash
   .venv/bin/python bot.py
   ```
   The SQLite database and tables are initialized automatically on startup via `init_db()`. Press `Ctrl+C` to stop.

---

## Training / Updating the Cricket Player Classifier

A pre-trained classifier (`models/player_classifier.joblib`) is included and covers 10 Indian cricket players (*Hardik Pandya, Jasprit Bumrah, KL Rahul, MS Dhoni, Ravindra Jadeja, Rishabh Pant, Rohit Sharma, Sachin Tendulkar, Shubman Gill, Virat Kohli*) with **95.7% 2-fold Stratified CV accuracy** (`LogisticRegression`) and calibrated unknown-face rejection (`cosine_threshold=0.416`, `prob_threshold=0.40`).

To add your own player photos or retrain:

1. Place clean front-facing images under `data/cricket_players/<Player Name>/` (or download curated Wikimedia Commons portraits automatically):
   ```bash
   .venv/bin/python scripts/train_cricket_classifier.py --download --per-player 5
   ```
2. Or train on an existing `data/cricket_players/` directory:
   ```bash
   .venv/bin/python scripts/train_cricket_classifier.py
   ```
The script validates single-face portraits with OpenCV, prunes mislabeled outliers, compares `LogisticRegression`, `KNeighborsClassifier(cosine)`, and `CalibratedClassifierCV(SVC)` (when `min_samples >= 4`), calibrates thresholds against `data/unknown_controls/`, and saves `models/player_classifier.joblib`.

---

## Commands & Keyboard Buttons

| Command | Description |
| --- | --- |
| `/start` | Welcome screen and persistent main reply keyboard |
| `/help` | Full command guide and quick-action inline buttons |
| `/ask <question>` | Ask any general knowledge or Python question (context-aware) |
| `/player` | Prompt to upload a photo and identify an Indian cricket player |
| `/players` | List trained cricket players and classifier CV accuracy |
| `/todo [action]` | Manage tasks (`list`, `add <task>`, `done <id>`, `del <id>`, `clear`) |
| `/remind [<time> <msg>]` | Schedule or view reminders (e.g. `/remind 15m Drink water`) |
| `/note [action]` | Save, list, or delete quick notes (`list`, `add <text>`, `del <id>`) |
| `/summarize <text>` | Summarize text into key bullet points |
| `/calc <expression>` | Safely evaluate math expressions |
| `/topics` | Generate a beginner-friendly Python learning roadmap |
| `/explain <concept>` | Explain a Python concept with example, pitfall, and exercise |
| `/code <task>` | Generate complete Python 3 code and an example run |
| `/quiz [topic]` | Start an interactive multiple-choice Python quiz |
| `/stats` | View tasks, reminders, notes, context messages, and usage stats |
| `/reset` | Clear your stored conversation context |
| `/model` | View live Gemini model details (and switch model if `ADMIN_ID`) |
| `/about` | View bot overview and stack information |

### Persistent Reply Keyboard
- **❓ Ask AI** · **🏏 Identify Player**
- **✅ To-Do List** · **⏰ Reminders**
- **📝 Quick Notes** · **📄 Summarize**
- **🧮 Calculator** · **📚 Python Topics**
- **💡 Explain Concept** · **💻 Generate Code**
- **🎯 Python Quiz** · **📊 My Stats**
- **🤖 Model Information** · **ℹ️ About Bot**

---

## Deploy on a Linux VPS (`systemd`)

1. Install Python and venv support:
   ```bash
   sudo apt update && sudo apt install -y python3 python3-venv unzip
   ```
2. Create a dedicated system user and copy the project into `/opt/python-learning-bot`:
   ```bash
   sudo useradd --system --create-home --shell /usr/sbin/nologin pybot
   sudo mkdir -p /opt/python-learning-bot
   sudo cp -a . /opt/python-learning-bot/
   sudo chown -R pybot:pybot /opt/python-learning-bot
   ```
3. Set up `.venv` and `.env` (`chmod 600 .env`), then create `/etc/systemd/system/python-learning-bot.service`:
   ```ini
   [Unit]
   Description=Python Learning Assistant Telegram Bot
   After=network-online.target
   Wants=network-online.target

   [Service]
   Type=simple
   User=pybot
   Group=pybot
   WorkingDirectory=/opt/python-learning-bot
   Environment=PYTHONUNBUFFERED=1
   ExecStart=/opt/python-learning-bot/.venv/bin/python /opt/python-learning-bot/bot.py
   Restart=always
   RestartSec=5
   TimeoutStopSec=20

   [Install]
   WantedBy=multi-user.target
   ```
4. Enable and monitor:
   ```bash
   sudo systemctl daemon-reload
   sudo systemctl enable --now python-learning-bot
   sudo journalctl -u python-learning-bot -f
   ```

---

## Database, Privacy & Security

- **SQLite tables** (`database/bot.db`):
  - `users`: Telegram user ID, username, first name, and timestamps
  - `usage_events`: feature usage counts
  - `conversation_messages`: rolling window of the latest 12 messages per user (cleared anytime via `/reset`)
  - `todos`, `notes`, and `reminders`: per-user tasks, notes, and scheduled reminders
- **Secret Protection**:
  - `.env` is ignored by `.gitignore` and never committed.
  - `SecretRedactingFormatter` in `bot.py` redacts `TELEGRAM_BOT_TOKEN` and `GEMINI_API_KEY` from all log lines and tracebacks, and noisy HTTP client loggers are quieted.

---

## Testing

Run the full unit test suite (42 tests):
```bash
.venv/bin/python -m unittest discover -s tests -v
```

Verify all Python files compile cleanly:
```bash
.venv/bin/python -m compileall -q bot.py config.py handlers keyboards services scripts tests
```

The test suite covers Telegram HTML formatting and code-fence splitting, document extraction (`.docx`, `.xlsx`, `.pptx`, `.odt`, `.rtf`, `.ipynb`, `.zip`, text/code, and binary fallback), cricket player recognition (OpenCV decoding, classifier inference, unknown-face rejection, and hybrid ML + AI merging), assistant tools (calculator, reminder parser, SQLite storage, context history), quiz parsing, admin model switching, and credential redaction.
