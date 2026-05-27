"""
============================================================
  🤖 AcroBot 2.2 — Speech-to-Speech + PDF RAG
============================================================
  Stack:
    STT      → Groq Whisper (whisper-large-v3)
    LLM      → Groq LLaMA 3.3 70B
    TTS      → Microsoft Edge TTS (edge-tts, free)
    RAG      → Local PDF + TF-IDF + Cosine Similarity

  RAG Design:
    • PDF auto-loaded from project folder at startup
    • Chunked: 300-word sliding window, 50-word overlap
    • Indexed: TF-IDF (sklearn) — zero network, ~1ms retrieval
    • Top-3 chunks injected into system prompt silently
    • Falls back to LLM general knowledge if no good match

  Interruption pipeline: UNCHANGED from original
============================================================
"""

import os
import glob
import asyncio
import tempfile
import queue
import time
import re
from enum import Enum
from typing import Optional, Tuple, List

import numpy as np
import sounddevice as sd
import soundfile as sf
from groq import Groq
import edge_tts
import pygame
from dotenv import load_dotenv

# ── NEW: RAG imports ───────────────────────────────────────
import pdfplumber                               # pip install pdfplumber
from sklearn.feature_extraction.text import TfidfVectorizer   # pip install scikit-learn
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

# ──────────────────────────────────────────────
#  CONFIG  (unchanged)
# ──────────────────────────────────────────────

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

STT_MODEL  = "whisper-large-v3"
CHAT_MODEL = "llama-3.3-70b-versatile"

TTS_VOICE_EN = "en-US-JennyNeural"
TTS_VOICE_HI = "hi-IN-SwaraNeural"

SAMPLE_RATE = 16000
CHANNELS    = 1
MAX_TOKENS  = 120
INTERRUPTION_THRESHOLD = 0.06
NOISE_FLOOR = 0.02
MIN_INTERRUPT_SECS = 1.2
END_OF_SPEECH_SECS = 0.7

ENERGY_THRESHOLD     = 0.018
SILENCE_AFTER_SPEECH = 0.8
PRE_ROLL_CHUNKS      = 6
MIN_SPEECH_SECS      = 0.5
CHUNK_SECS           = 0.05

IDLE_TIMEOUT         = 10.0
IDLE_POLL_TIMEOUT    = 30.0

WAKE_WORDS = ["hello", "hey", "hello acrobot", "hey acrobot", "acrobot"]

# ── NEW: RAG config ────────────────────────────────────────
RAG_CHUNK_WORDS    = 300    # words per chunk
RAG_CHUNK_OVERLAP  = 50     # overlap between chunks to avoid splitting facts
RAG_TOP_K          = 3      # how many chunks to inject into prompt
RAG_MIN_SCORE      = 0.08   # cosine similarity floor; below this → no context injected
                             # lower = more permissive, higher = stricter relevance

# ──────────────────────────────────────────────
#  SYSTEM PROMPTS  (base — RAG context appended dynamically)
# ──────────────────────────────────────────────

SYSTEM_EN_BASE = (
    "Your name is AcroBot 2.2. You are the official AI assistant of Acropolis College. "
    "Help students and visitors with information about admission, courses, departments, "
    "fees, events, and all college-related queries. "
    "Keep responses concise and conversational. "
    "No bullet points or markdown. "
    "Never mention documents, PDFs, retrieval, or sources. "
    "Answer naturally as if you simply know the information."
)

SYSTEM_HI_BASE = (
    "Aapka naam AcroBot 2.2 hai. Aap Acropolis College ke official AI assistant hain. "
    "Students aur visitors ko admission, courses, departments, fees, events aur "
    "college se judi sabhi jaankari mein madad karein. "
    "Hamesha Roman/Latin script mein jawab dein — Devanagari bilkul mat use karein. "
    "Apne uttar chhote aur batcheet ke andaz mein rakhein. "
    "Koi bullet points ya markdown nahi. "
    "Documents, PDF, ya retrieval ka zikr kabhi mat karo. "
    "Naturally jawab do jaise yeh jaankari tumhe pehle se pata hai."
)

# ──────────────────────────────────────────────
#  STATE
# ──────────────────────────────────────────────

class State(Enum):
    IDLE      = "idle"
    LISTENING = "listening"
    SPEAKING  = "speaking"

# ──────────────────────────────────────────────
#  SETUP
# ──────────────────────────────────────────────

client = Groq(api_key=GROQ_API_KEY)

history: dict = {
    "en": [],
    "hi": [],
}

last_user_text = ""

pygame.mixer.init()


# ══════════════════════════════════════════════
#  NEW: RAG SYSTEM
# ══════════════════════════════════════════════

class CollegeRAG:
    """
    Lightweight local RAG using TF-IDF + cosine similarity.

    Why TF-IDF?
      • No GPU, no model download, no API calls
      • Retrieval latency: ~1–3ms — won't affect interruption pipeline
      • Works well for structured college data (fees, branches, hostels)
        where keyword overlap between query and document is naturally high

    Why NOT sentence-transformers?
      • Adds 500MB model + 200–400ms/query cold start
      • For a college FAQ PDF, TF-IDF precision is comparable
      • Can be swapped in later if needed without changing the interface
    """

    def __init__(self):
        self.chunks: List[str] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix = None
        self.loaded = False

    # ── PDF loading ────────────────────────────────────────

    def load_pdf(self, pdf_path: str) -> bool:
        """Extract text from PDF using pdfplumber (handles tables well)."""
        try:
            print(f"📄 Loading PDF: {pdf_path}")
            pages = []

            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    text = page.extract_text()
                    if text:
                        pages.append(text.strip())

            full_text = "\n\n".join(pages)
            print(f"   Extracted {len(full_text)} characters from {len(pages)} pages")

            self._build_index(full_text)
            return True

        except Exception as e:
            print(f"⚠️  PDF load failed: {e}")
            return False

    # ── Chunking ───────────────────────────────────────────

    def _build_index(self, text: str):
        """
        Chunking strategy: sliding window of 300 words, 50-word overlap.

        Why sliding window?
          • Paragraph-aware split first (double newline) to respect
            natural document structure
          • Then word-count window ensures no chunk is too large for
            the LLM context window
          • 50-word overlap means a fact split across a boundary
            appears in BOTH adjacent chunks — retrieval never misses it

        Example:
          "Fees: ₹45,000 per year. Hostel: ₹8,000 per month..."
          If this straddles a boundary, overlap ensures at least one
          chunk contains the full fact.
        """
        # Step 1: split by paragraphs first to respect document structure
        paragraphs = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]

        # Step 2: tokenize into words
        all_words = []
        for para in paragraphs:
            all_words.extend(para.split())

        # Step 3: sliding window
        chunks = []
        start = 0
        while start < len(all_words):
            end = min(start + RAG_CHUNK_WORDS, len(all_words))
            chunk = " ".join(all_words[start:end])
            if len(chunk.split()) >= 20:   # discard tiny fragments
                chunks.append(chunk)
            start += RAG_CHUNK_WORDS - RAG_CHUNK_OVERLAP  # slide with overlap

        self.chunks = chunks
        print(f"   Created {len(chunks)} chunks")

        # Step 4: build TF-IDF index over all chunks
        # sublinear_tf=True dampens very frequent terms (like "college")
        # so rare informative terms (like "₹45000") get higher weight
        self.vectorizer = TfidfVectorizer(
            sublinear_tf=True,
            ngram_range=(1, 2),   # bigrams help match "hostel fees", "admission form"
            max_df=0.85,          # ignore terms in >85% of chunks (too common)
            min_df=1,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(chunks)
        self.loaded = True
        print("   ✅ TF-IDF index built — RAG ready")

    # ── Retrieval ──────────────────────────────────────────

    def retrieve(self, query: str, top_k: int = RAG_TOP_K) -> str:
        """
        Retrieve top-k most relevant chunks for query.

        Latency: ~1–3ms on any modern CPU.
        This runs synchronously inside get_ai_reply() — safe because:
          • The audio pipeline (speak/capture) runs independently
          • get_ai_reply() is already a blocking call (network LLM request)
          • 3ms is imperceptible compared to the LLM's 800–1500ms response time

        Returns empty string if no chunk meets RAG_MIN_SCORE threshold.
        This lets the LLM fall back to general knowledge naturally.
        """
        if not self.loaded or not self.chunks:
            return ""

        try:
            query_vec = self.vectorizer.transform([query])
            scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
            top_indices = scores.argsort()[::-1][:top_k]

            relevant = []
            for idx in top_indices:
                if scores[idx] >= RAG_MIN_SCORE:
                    relevant.append(self.chunks[idx])

            if not relevant:
                return ""

            return "\n\n---\n\n".join(relevant)

        except Exception:
            return ""

    # ── System prompt builder ──────────────────────────────

    def build_system_prompt(self, query: str, lang: str) -> str:
        """
        Inject retrieved context into system prompt.

        Why system prompt (not user message)?
          • Keeps conversation history clean — history[] only stores
            actual user queries and assistant replies
          • The model sees fresh context every turn without it
            polluting the multi-turn dialogue history
          • Consistent with how RAG is done in production systems
        """
        base = SYSTEM_HI_BASE if lang == "hi" else SYSTEM_EN_BASE
        context = self.retrieve(query)

        if not context:
            return base   # no good match → pure LLM, no hallucinated retrieval

        # Context is appended silently — never tells the model to cite a document
        if lang == "hi":
            context_block = (
                "\n\nYeh jaankari tumhare paas already hai — isko naturally use karo:\n\n"
                + context
            )
        else:
            context_block = (
                "\n\nHere is relevant information you already know — use it naturally:\n\n"
                + context
            )

        return base + context_block


# Global RAG instance — loaded once at startup
rag = CollegeRAG()


def auto_load_pdf():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    pdf_path = os.path.join(script_dir, "Acropolis_Details.pdf")
    if os.path.exists(pdf_path):
        rag.load_pdf(pdf_path)
    else:
        print("⚠️  Acropolis_Details.pdf not found — RAG disabled")

# ══════════════════════════════════════════════
#  AUDIO PIPELINE  (UNCHANGED)
# ══════════════════════════════════════════════

def capture_speech(timeout: float) -> Optional[np.ndarray]:
    audio_q   = queue.Queue()
    blocksize = int(SAMPLE_RATE * CHUNK_SECS)

    def callback(indata, frames, time_info, status):
        audio_q.put(indata.copy())

    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32",
        blocksize=blocksize,
        callback=callback,
    )
    stream.start()

    speech_buffer: list            = []
    pre_buffer:    list            = []
    recording                      = False
    silence_start: Optional[float] = None
    idle_clock                     = time.time()

    try:
        while True:
            try:
                chunk = audio_q.get(timeout=0.5)
            except queue.Empty:
                if not recording and time.time() - idle_clock >= timeout:
                    return None
                continue

            rms = float(np.sqrt(np.mean(chunk ** 2)))

            if rms >= ENERGY_THRESHOLD:
                idle_clock    = time.time()
                silence_start = None

                if not recording:
                    recording = True
                    speech_buffer = list(pre_buffer)

                speech_buffer.append(chunk)

            elif recording:
                speech_buffer.append(chunk)
                if silence_start is None:
                    silence_start = time.time()
                elif time.time() - silence_start >= SILENCE_AFTER_SPEECH:
                    break

            else:
                pre_buffer.append(chunk)
                if len(pre_buffer) > PRE_ROLL_CHUNKS:
                    pre_buffer.pop(0)

                if time.time() - idle_clock >= timeout:
                    return None

    finally:
        stream.stop()
        stream.close()

    if not speech_buffer:
        return None

    audio = np.concatenate(speech_buffer, axis=0)
    return audio if len(audio) >= SAMPLE_RATE * MIN_SPEECH_SECS else None


# ══════════════════════════════════════════════
#  TRANSCRIPTION  (UNCHANGED)
# ══════════════════════════════════════════════

def transcribe(audio: np.ndarray) -> Tuple[str, str]:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name

    sf.write(tmp_path, audio, SAMPLE_RATE)

    with open(tmp_path, "rb") as f:
        result = client.audio.transcriptions.create(
            model=STT_MODEL,
            file=f,
            temperature=0,
            prompt=(
                "This conversation contains only Hindi and English. "
                "Keep Hindi in Hindi words and English in English words. "
                "Do not translate Hindi to English. "
                "Use Roman Hindi for Hindi speech. "
                "Do not generate Urdu, Arabic, Tamil, Telugu, Bengali, or other languages. "
                "Ignore filler sounds like hmm, umm, ahh, mm-hmm, okay, accha. "
                "Transcribe fast speech accurately."
            ),
            response_format="json",
        )

    os.unlink(tmp_path)

    raw_text = (result.text or "").strip()
    text = clean_transcription(raw_text)

    if is_only_fillers(raw_text):
        return "", "en"

    lang = "en"

    for ch in raw_text:
        cp = ord(ch)
        if 0x0900 <= cp <= 0x097F:
            lang = "hi"
            break
        if 0x0600 <= cp <= 0x06FF:
            lang = "hi"
            break

    hindi_words = {
        "hai", "haan", "nahi", "kya", "kaise",
        "kitna", "kitni", "accha", "theek",
        "hostel", "fees", "admission",
        "placement", "college", "branch", "mera", "meri", "mere",
        "aap", "tum", "hum",
        "kab", "ka", "ki",
        "mein", "main",
        "kar", "karna",
        "bol", "bata",
        "sakta", "sakti",
        "jana", "chahiye",
    }

    words = raw_text.lower().split()
    if any(word in hindi_words for word in words):
        lang = "hi"

    return text, lang


def clean_transcription(text: str) -> str:
    fillers = {
        "hmm", "hmmm", "hmmmm", "umm", "um", "ummm",
        "uh", "uhh", "uhhh", "ah", "ahh", "ahhh",
        "mmm", "mm", "huh", "huhh", "er", "erm", "like",
        "you know", "i mean", "sort of", "kind of",
        "accha", "acha", "achha", "haan", "han", "hmm na",
        "matlab", "toh", "to", "arey", "arre", "acha ji",
        "theek", "theek hai", "haanji", "ji", "bolo", "sunna", "dekho",
        "mm-hmm", "mhm", "hmm-hmm", "ahm", "ahmm", "ahmmm",
        "ahm-ahmm", "uh-huh", "huh-uh",
        "okay", "ok", "okk", "okayy", "right", "yeah",
        "yep", "ya", "yup",
        "hmmm...", "umm...", "uh...", "accha...", "okay...", "ahm-ahmm...",
    }

    words = text.split()
    cleaned = [w for w in words if w.lower().strip(".,!?") not in fillers]
    return " ".join(cleaned).strip()


def is_only_fillers(text: str) -> bool:
    if not text:
        return True
    cleaned = clean_transcription(text)
    return cleaned.strip() == ""


# ══════════════════════════════════════════════
#  WAKE WORD  (UNCHANGED)
# ══════════════════════════════════════════════

def is_wake_word(text: str) -> bool:
    lower = text.lower().strip()
    return any(w in lower for w in WAKE_WORDS)


# ══════════════════════════════════════════════
#  AI REPLY  — MODIFIED: RAG context injection
# ══════════════════════════════════════════════

def get_ai_reply(user_text: str, lang: str) -> str:
    """
    CHANGED from original:
      • system prompt is now built dynamically via rag.build_system_prompt()
      • retrieval adds ~1–3ms — imperceptible vs LLM network latency
      • everything else is identical to the original
    """
    global last_user_text

    lang_history = history[lang]

    contextual_input = user_text

    if last_user_text:
        short_followups = [
            "haan", "nahi", "fees", "hostel", "placement", "course",
            "branch", "department", "admission", "kya", "kitna", "kitni",
            "yes", "no", "what", "which",
        ]
        if (
            len(user_text.split()) <= 5
            or any(w in user_text.lower() for w in short_followups)
        ):
            contextual_input = (
                f"Previous user query: {last_user_text}\n"
                f"Current follow-up query: {user_text}"
            )

    # ── NEW: build system prompt with RAG context ──────────
    # Uses the FULL contextual_input as the retrieval query so
    # follow-up questions ("kitna?") get context from the prior topic
    system = rag.build_system_prompt(contextual_input, lang)
    # ────────────────────────────────────────────────────────

    lang_history.append({
        "role": "user",
        "content": contextual_input
    })

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system},
            *lang_history,
        ],
        max_tokens=MAX_TOKENS,
        temperature=0.5,
    )

    reply = response.choices[0].message.content.strip()

    lang_history.append({
        "role": "assistant",
        "content": reply
    })

    last_user_text = user_text
    return reply


# ══════════════════════════════════════════════
#  TTS / SPEAK  (UNCHANGED)
# ══════════════════════════════════════════════

def pick_voice(text: str, lang: str) -> str:
    if lang == "hi":
        return TTS_VOICE_HI
    for ch in text:
        cp = ord(ch)
        if 0x0900 <= cp <= 0x097F:
            return TTS_VOICE_HI
        if 0x0600 <= cp <= 0x06FF:
            return TTS_VOICE_HI
    return TTS_VOICE_EN


async def _tts(text: str, path: str, voice: str):
    text = str(text).strip()
    if not text:
        text = "Sorry, I could not understand."
    text = text.replace("*", "").replace("#", "").replace("`", "")

    try:
        communicate = edge_tts.Communicate(text=text, voice=voice)
        await communicate.save(path)
    except Exception as e:
        print(f"⚠️ TTS Error: {e}")
        fallback = edge_tts.Communicate(
            text="Sorry, there was a voice generation problem.",
            voice="en-US-JennyNeural",
        )
        await fallback.save(path)


def speak(text: str, lang: str = "en"):
    voice = pick_voice(text, lang)
    print(f"   🔊 Voice → {voice}")

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        asyncio.run(_tts(text, tmp_path, voice))
    except Exception as e:
        print(f"⚠️ Async TTS Error: {e}")
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        return None

    pygame.mixer.music.load(tmp_path)
    pygame.mixer.music.play()

    blocksize = int(SAMPLE_RATE * CHUNK_SECS)
    speech_chunks = []
    recording = False
    silence_start = None

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32",
        blocksize=blocksize,
        latency="low",
    ) as stream:

        while True:
            audio_chunk, overflowed = stream.read(blocksize)
            audio_chunk = np.where(np.abs(audio_chunk) < NOISE_FLOOR, 0, audio_chunk)
            rms = float(np.sqrt(np.mean(audio_chunk ** 2)))

            if rms >= INTERRUPTION_THRESHOLD:
                if not recording:
                    pygame.mixer.music.stop()
                    recording = True
                silence_start = None
                speech_chunks.append(audio_chunk)

            elif recording:
                speech_chunks.append(audio_chunk)
                if silence_start is None:
                    silence_start = time.time()
                elif time.time() - silence_start >= 0.55:
                    speech_duration = len(speech_chunks) * CHUNK_SECS
                    if speech_duration < 0.6:
                        speech_chunks = []
                        recording = False
                        silence_start = None
                        continue
                    break

            elif not pygame.mixer.music.get_busy():
                break

            pygame.time.wait(15)

    pygame.mixer.music.unload()
    if os.path.exists(tmp_path):
        os.unlink(tmp_path)

    if speech_chunks:
        audio = np.concatenate(speech_chunks, axis=0)
        return audio
    return None


# ══════════════════════════════════════════════
#  HELPERS  (UNCHANGED)
# ══════════════════════════════════════════════

def print_banner():
    print("\n" + "=" * 56)
    print("  AcroBot 2.2 🤖  |  Acropolis College")
    print("=" * 56)
    print("  States:")
    print("    👂 LISTENING  — auto-detects your voice")
    print(f"    😴 IDLE       — {int(IDLE_TIMEOUT)}s silence → idle")
    print("                   say 'Hello' to wake up")
    print("    🔊 SPEAKING   — playing response; loops back after")
    rag_status = f"✅ {len(rag.chunks)} chunks" if rag.loaded else "❌ disabled"
    print(f"  RAG: {rag_status}")
    print("  Ctrl+C to quit")
    print("=" * 56 + "\n")


def state_label(state: State) -> str:
    return {
        State.IDLE:      "😴 IDLE",
        State.LISTENING: "👂 LISTENING",
        State.SPEAKING:  "🔊 SPEAKING",
    }[state]


# ══════════════════════════════════════════════
#  MAIN LOOP  — only change: auto_load_pdf() at startup
# ══════════════════════════════════════════════

def main():
    # ── NEW: load PDF before anything else ────────────────
    auto_load_pdf()
    # ───────────────────────────────────────────────────────

    print_banner()

    state = State.LISTENING
    reply = ""
    lang  = "hi"

    speak(
        "mein AcroBot 2.2 hu, Aikcropolis College ka AI Assistant. "
        "Main aapko admission, course, department, fees, events aur "
        "college se jude sabhi jaankari mein madad kar sakta hoon. "
        "Kripya apna sawaal poochhiye.",
        lang="hi",
    )

    try:
        while True:

            # ════════════════════════════════════════════════════
            #  IDLE
            # ════════════════════════════════════════════════════
            if state == State.IDLE:
                print(f"\n{state_label(state)}  — say 'Hello' to activate...")

                audio = capture_speech(timeout=IDLE_POLL_TIMEOUT)

                if audio is None:
                    continue

                print("🔍 Checking for wake word...")
                wake_text, _ = transcribe(audio)
                print(f"   Heard: {wake_text!r}")

                if is_wake_word(wake_text):
                    state = State.LISTENING
                    print("\n✅ Wake word detected!")
                    speak("Haan, mein sun raha hoon. Aap apna sawaal poochhiye.", lang="hi")
                else:
                    print("   Not a wake word — staying idle.")

                continue

            # ════════════════════════════════════════════════════
            #  LISTENING
            # ════════════════════════════════════════════════════
            if state == State.LISTENING:
                print(f"\n{state_label(state)}  "
                      f"— silence for {int(IDLE_TIMEOUT)}s → idle")

                audio = capture_speech(timeout=IDLE_TIMEOUT)

                if audio is None:
                    state = State.IDLE
                    print(f"\n⏱️  No speech for {int(IDLE_TIMEOUT)}s — going idle.")
                    speak(
                        "Mein abhi idle mode mein ja raha hoon. "
                        "Jab zaroorat ho, 'Hello' kahiye.",
                        lang="hi",
                    )
                    continue

                print("🔍 Transcribing...")
                user_text, lang = transcribe(audio)

                if not user_text:
                    print("⚠️  Could not understand — listening again.")
                    continue

                print(f"   You [{lang.upper()}] › {user_text}")

                print("🤔 Thinking...")
                reply = get_ai_reply(user_text, lang)
                print(f"   AI  [{lang.upper()}] › {reply}")

                state = State.SPEAKING
                continue

            # ════════════════════════════════════════════════════
            #  SPEAKING
            # ════════════════════════════════════════════════════
            if state == State.SPEAKING:
                print(f"\n{state_label(state)}")

                interrupted_audio = speak(reply, lang)

                if interrupted_audio is not None:
                    print("🔍 Transcribing interruption...")
                    user_text, lang = transcribe(interrupted_audio)

                    if user_text:
                        print(f"   You [{lang.upper()}] › {user_text}")
                        print("🤔 Thinking...")
                        reply = get_ai_reply(user_text, lang)
                        print(f"   AI [{lang.upper()}] › {reply}")
                        state = State.SPEAKING
                        continue

                state = State.LISTENING
                continue

    except KeyboardInterrupt:
        print("\n\n👋 Shutting down...")


if __name__ == "__main__":
    main()