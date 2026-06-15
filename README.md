# Jarvis-3.2
RAG based chatbot with interruption feature 
---

# Follow these steps to run

## Step 1: Create a virtual environment

```bash
python -m venv acrobot-env
```

---

## Step 2: Activate the virtual environment

### Windows

```bash
acrobot-env\Scripts\activate
```

### Linux / Mac

```bash
source acrobot-env/bin/activate
```

---

## Step 2.1: Windows PowerShell Fix

If activation is blocked on Windows PowerShell:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate again:

```bash
acrobot-env\Scripts\activate
```

---

## Step 3: Upgrade pip

```bash
python -m pip install --upgrade pip
```

---

# Step 4: Install dependencies

```bash
python -m pip install groq edge-tts pygame sounddevice soundfile numpy python-dotenv pymupdf requests scikit-learn
```

---

# Step 5: Create .env file

Create a `.env` file in the project folder and add:

```env
GROQ_API_KEY=your_groq_api_key_here
```

---

# Step 6: Run the chatbot

```bash
python acrobot.py
```

---

# Wake Words

You can activate the chatbot using:

- Hello
- Hey
- Hello Acrobot
- Acrobot

---

# Notes

- Internet connection is required
- First startup may take some time
- Works best with a microphone and speaker
