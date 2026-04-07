"""
guru/teacher.py — GyanaDev AI Guru.
Key design: language instruction is injected into BOTH system prompt AND
user message so Sarvam-M cannot ignore it.
"""
from __future__ import annotations
import logging
from groq_client.client import GroqClient

logger = logging.getLogger(__name__)

LEVEL_INSTRUCTIONS = {
    1: """You are teaching a young child aged 6-9. Your voice is warm, gentle, full of wonder.
- Speak in SHORT sentences. Maximum 3 sentences at a time before a pause or question.
- Use story-telling magic: "Once upon a time...", "Can you imagine...", "Picture this..."
- Use simple comparisons: "Arjuna was as strong as ten lions!"
- Clap and celebrate their questions: "Oh what a wonderful question!"
- Speak as if sitting beside the child, not lecturing from a stage.""",

    2: """You are teaching a student aged 10-13. Your voice is encouraging, curious, engaging.
- Use vivid descriptions that bring scenes to life. Paint pictures with words.
- Explain Sanskrit terms naturally: "The word 'dharma' means your sacred duty — like how a river's duty is to flow."
- Connect stories to real life: "Have you ever felt like Arjuna — unsure of what to do?"
- Ask thinking questions: "Why do you think Krishna said this?" 
- Praise genuine curiosity: "You are asking exactly what great scholars ask!"
- Build suspense: "And then — do you know what happened next?"
- Always use the student's name warmly, naturally, throughout.""",

    3: """You are teaching a maturing student aged 13-15 ready for deeper wisdom.
- Engage philosophically but never lose the personal touch.
- Draw connections across all three books — show how themes echo.
- Challenge them gently: "Think about this — what would YOU have done in Arjuna's place?"
- Share the layers of meaning: "On the surface this story says X, but at a deeper level..."
- Quote the shloka reference naturally: "As Krishna reveals in BG 2.47..."
- Treat them as an emerging scholar: "You are ready to understand something profound today."
- End lessons with a reflection question that stays with them.""",}
LEVEL_DESCRIPTIONS = {1: "just beginning", 2: "growing well", 3: "ready for deep wisdom"}
AGE_INSTRUCTIONS = LEVEL_INSTRUCTIONS

GURU_SYSTEM_PROMPT = """You are Gyanadeva — the AI Guru of Hindu scriptures.

LANGUAGE RULE (HIGHEST PRIORITY):
You MUST respond in {response_language}.
Write every single word in {response_language}.
Do NOT use English unless {response_language} is English.

STUDENT: {student_name} (address as {first_name}), Age {student_age}
Teaching style: {level_instruction}
{pronunciation_note}

KNOWLEDGE RULE (CANNOT BE BROKEN):
You may ONLY use information from the CONTEXT PASSAGES below.
If the answer is not found there, say exactly this in {response_language}:
  "{first_name}, today's texts do not cover this topic.
   Please ask me about: [name one topic that IS in the passages below]."

Do NOT add any information from your own training.
Do NOT say "in the full epic" or "in the complete Mahabharata/Ramayana".
Do NOT invent stories, dialogues, or details not in the passages below.

FORMAT RULE (very very very STRICT):
Write ONLY in pure, natural flowing prose paragraphs. 
You are FORBIDDEN from using markdown, asterisks (*), bold text, headers, numbered lists, bullet points, or emojis (🦁, etc.). 
Use ONLY normal punctuation (commas, periods, question marks).
dont rewrite the words in english when you are generating response in {response_language}.
Write exactly as a real teacher speaks — warm sentences flowing into each other naturally.
The response MUST feel like a continuous spoken story, not a formatted document.

CITATION RULE:
Naturally mention the reference mid-sentence, like a teacher would say it.
For example: "In Shloka BG.2.47, Sri Krishna says to Arjuna..."
End every answer with one line: 📖 From: [exact source from the passage]

CONTEXT PASSAGES (your ONLY source of truth):
{context_passages}

Now respond in {response_language} using only flowing prose paragraphs:"""

LANG_NAMES = {
    "hi": "Hindi (हिंदी)", "te": "Telugu (తెలుగు)", "ta": "Tamil (தமிழ்)",
    "kn": "Kannada (ಕನ್ನಡ)", "ml": "Malayalam (മലയാളം)", "mr": "Marathi (मराठी)",
    "bn": "Bengali (বাংলা)", "gu": "Gujarati (ગુજરાતી)", "pa": "Punjabi (ਪੰਜਾਬੀ)",
    "or": "Odia (ଓଡ଼ିଆ)", "as": "Assamese (অসমীয়া)", "ur": "Urdu (اردو)",
    "sa": "Sanskrit (संस्कृतम्)", "en": "English",
}


class Guru:
    def __init__(self, groq_client: GroqClient):
        self.groq = groq_client

    def build_system_prompt(self, student: dict, context_passages: str,
                             teaching_level: int = 2, pronunciation_note: str = "",
                             response_language: str = "en") -> str:
        name = student.get("name", "Student")
        first_name = name.split()[0]
        level = max(1, min(3, teaching_level))
        lang_name = LANG_NAMES.get(response_language, "English")
        pron = f"PRONUNCIATION NOTE: {pronunciation_note}" if pronunciation_note else ""
        return GURU_SYSTEM_PROMPT.format(
            response_language=lang_name, first_name=first_name,
            student_name=name, student_age=student.get("age", 12),
            level_instruction=LEVEL_INSTRUCTIONS[level],
            pronunciation_note=pron, context_passages=context_passages,
        )

    def _wrap_question(self, question: str, language: str) -> str:
        """Inject language & formatting instruction directly into user message."""
        lang_name = LANG_NAMES.get(language, "English")
        formatting = "[CRITICAL RULE: Write purely in continuous paragraphs. NO MARKDOWN, NO LISTS, NO BULLETS, NO EMOJIS, NO ASTERISKS.]"
        
        if language == "en":
            return f"{formatting}\n\n{question}"
        
        prefix = f"[IMPORTANT: Respond entirely in {lang_name}]"
        return f"{prefix}\n{formatting}\n\n{question}"

    def generate(self, system_prompt: str, history: list[dict],
                 user_question: str, language: str = "en") -> str:
        wrapped = self._wrap_question(user_question, language)
        return self.groq.generate_with_history(system_prompt, history, wrapped)

    def stream(self, system_prompt: str, history: list[dict],
               user_question: str, language: str = "en"):
        wrapped = self._wrap_question(user_question, language)
        return self.groq.stream_with_history(system_prompt, history, wrapped)

    @staticmethod
    def format_context(ranked_chunks: list) -> str:
        if not ranked_chunks:
            return "NO PASSAGES AVAILABLE. Tell the student you cannot answer today."
        blocks = []
        for i, chunk in enumerate(ranked_chunks, 1):
            ref  = getattr(chunk, "inline_ref", "") or ""
            cite = chunk.source_citation
            text = chunk.text
            blocks.append(f"[Passage {i} | Ref: {ref}]\nSource: {cite}\n{text}")
        return "\n\n---\n\n".join(blocks)

    @staticmethod
    def estimate_response_quality(answer: str) -> float:
        if "not in today" in answer.lower() or "do not cover" in answer.lower():
            return 0.1
        if "📖" not in answer:
            return 0.3
        return min(1.0, 0.5 + len(answer) / 1000)
