"""
Project 1 — Rule-Based AI Chatbot
DecodeLabs Industrial Training Kit | Batch 2026

GOAL
    A simple rule-based chatbot that responds to predefined user inputs
    using if-else / dictionary logic, running in a continuous loop.

ARCHITECTURE (per the IPO model in the brief)
    INPUT   -> Phase 1: Sanitization & Normalization (lower + strip)
    PROCESS -> Phase 2: Intent Matching via dictionary .get() lookup (O(1))
    OUTPUT  -> Phase 3: Response generation + the infinite loop / kill command

WHY A DICTIONARY INSTEAD OF IF-ELIF
    An if-elif ladder checks rules one by one: O(n) time, and it gets
    slower and messier as you add more intents (see "the anti-pattern"
    in the deck). A dictionary maps input directly to output in constant
    time, O(1), no matter how many intents you have. responses.get(key,
    fallback) does the lookup AND the fallback in a single atomic step.
"""

import random


# ---------------------------------------------------------------------------
# KNOWLEDGE BASE
# Each "intent" maps a list of phrases a user might type to a list of
# possible replies. Storing multiple replies per intent (and picking one
# at random) is a cheap way to give the bot a bit of personality without
# breaking the "explicit rules" requirement — it's still 100% deterministic
# rule lookup, just with a random choice at the final step.
# ---------------------------------------------------------------------------

KNOWLEDGE_BASE = {
    "greeting": {
        "triggers": ["hello", "hi", "hey", "good morning", "good evening", "yo"],
        "replies": [
            "Hey there! How can I help you today?",
            "Hello! What can I do for you?",
            "Hi! Good to see you.",
        ],
    },
    "farewell": {
        "triggers": ["bye", "goodbye", "see you", "exit", "quit"],
        "replies": [
            "Goodbye! Have a great day.",
            "See you next time!",
        ],
    },
    "thanks": {
        "triggers": ["thanks", "thank you", "appreciate it", "thx"],
        "replies": [
            "You're welcome!",
            "Anytime, happy to help.",
        ],
    },
    "identity": {
        "triggers": ["who are you", "what are you", "your name"],
        "replies": [
            "I'm a rule-based chatbot built for DecodeLabs' Project 1.",
            "Just a friendly logic engine — no neural networks here, only if-else!",
        ],
    },
    "wellbeing": {
        "triggers": ["how are you", "how's it going", "how are things"],
        "replies": [
            "I'm running smoothly, thanks for asking! How about you?",
            "All systems green. How can I help?",
        ],
    },
    "capabilities": {
        "triggers": ["what can you do", "help", "what do you do"],
        "replies": [
            "I can respond to greetings, answer a few questions about myself, "
            "and say goodbye properly. Try saying 'hello' or 'who are you'!",
        ],
    },
    "joke": {
        "triggers": ["tell me a joke", "make me laugh", "joke"],
        "replies": [
            "Why do programmers prefer dark mode? Because light attracts bugs.",
            "I'd tell you a UDP joke, but you might not get it.",
        ],
    },
}

# Flatten {trigger phrase: intent_name} for fast O(1) lookup at runtime.
# This is the actual "responses" dictionary the brief describes on page 15.
TRIGGER_TO_INTENT = {
    phrase: intent
    for intent, data in KNOWLEDGE_BASE.items()
    for phrase in data["triggers"]
}

FALLBACK_REPLIES = [
    "I do not understand. Could you rephrase that?",
    "Sorry, I don't have a rule for that yet.",
    "Hmm, I'm not trained on that one. Try 'help' to see what I can do.",
]

EXIT_INTENT = "farewell"


def sanitize(raw_input: str) -> str:
    """Phase 1: Input & Sanitization.
    Lowercases and strips whitespace so 'Hello', ' hello ', and 'HELLO'
    all match the same rule.
    """
    return raw_input.lower().strip()


def get_intent(clean_input: str):
    """Phase 2: Intent Matching.
    O(1) dictionary lookup instead of an O(n) if-elif ladder.
    Returns the intent name, or None if no rule matches (-> fallback).
    """
    return TRIGGER_TO_INTENT.get(clean_input)


def get_response(intent: str) -> str:
    """Phase 3: Response Generation.
    Picks a reply for the matched intent, or a fallback if intent is None.
    """
    if intent is None:
        return random.choice(FALLBACK_REPLIES)
    return random.choice(KNOWLEDGE_BASE[intent]["replies"])


def run_chatbot():
    """The Heartbeat: an infinite loop that stays alive until the kill
    command (an exit/farewell trigger) is received.
    """
    print("=" * 50)
    print(" DecodeLabs Rule-Based Chatbot — Project 1")
    print(" Type 'hello' to start, or 'bye'/'exit' to quit.")
    print("=" * 50)

    while True:
        raw_input_text = input("\nYou: ")
        clean_input = sanitize(raw_input_text)

        intent = get_intent(clean_input)
        response = get_response(intent)

        print(f"Bot: {response}")

        # Kill Command: break the loop on any farewell trigger.
        if intent == EXIT_INTENT:
            break


if __name__ == "__main__":
    run_chatbot()
