"""
Text to Gloss Conversion Module
Converts natural language text to sign language glosses
"""
import re
from typing import List, Dict
import json

class TextToGlossConverter:
    """Convert natural language text to sign language glosses"""
    
    def __init__(self):
        """Initialize the converter with common word mappings"""
        # Common word to gloss mappings
        self.word_to_gloss = {
            # Pronouns
            "i": "I",
            "me": "I",
            "my": "MY",
            "mine": "MY",
            "you": "YOU",
            "your": "YOUR",
            "yours": "YOUR",
            "he": "HE",
            "she": "SHE",
            "his": "HIS",
            "her": "HER",
            "we": "WE",
            "our": "OUR",
            "they": "THEY",
            "their": "THEIR",
            
            # Common verbs
            "am": "BE",
            "is": "BE",
            "are": "BE",
            "was": "BE",
            "were": "BE",
            "have": "HAVE",
            "has": "HAVE",
            "had": "HAVE",
            "do": "DO",
            "does": "DO",
            "did": "DO",
            "will": "WILL",
            "would": "WILL",
            "can": "CAN",
            "could": "CAN",
            "want": "WANT",
            "need": "NEED",
            "like": "LIKE",
            "love": "LOVE",
            "know": "KNOW",
            "think": "THINK",
            "see": "SEE",
            "go": "GO",
            "come": "COME",
            "eat": "EAT",
            "drink": "DRINK",
            "sleep": "SLEEP",
            "work": "WORK",
            "study": "STUDY",
            "learn": "LEARN",
            "teach": "TEACH",
            "help": "HELP",
            "make": "MAKE",
            "give": "GIVE",
            "take": "TAKE",
            "get": "GET",
            
            # Common nouns
            "water": "WATER",
            "food": "FOOD",
            "home": "HOME",
            "house": "HOUSE",
            "school": "SCHOOL",
            "college": "COLLEGE",
            "university": "UNIVERSITY",
            "work": "WORK",
            "job": "JOB",
            "family": "FAMILY",
            "friend": "FRIEND",
            "mother": "MOTHER",
            "mom": "MOTHER",
            "father": "FATHER",
            "dad": "FATHER",
            "brother": "BROTHER",
            "sister": "SISTER",
            "child": "CHILD",
            "children": "CHILD",
            "boy": "BOY",
            "girl": "GIRL",
            "man": "MAN",
            "woman": "WOMAN",
            "people": "PEOPLE",
            "person": "PERSON",
            "book": "BOOK",
            "pen": "PEN",
            "paper": "PAPER",
            "phone": "PHONE",
            "computer": "COMPUTER",
            "car": "CAR",
            "bus": "BUS",
            "train": "TRAIN",
            
            # Greetings & Common phrases
            "hello": "HELLO",
            "hi": "HELLO",
            "goodbye": "GOODBYE",
            "bye": "GOODBYE",
            "please": "PLEASE",
            "sorry": "SORRY",
            "excuse": "EXCUSE",
            "welcome": "WELCOME",
            "yes": "YES",
            "no": "NO",
            "ok": "OK",
            "okay": "OK",
            "good": "GOOD",
            "bad": "BAD",
            "nice": "NICE",
            "beautiful": "BEAUTIFUL",
            "happy": "HAPPY",
            "sad": "SAD",
            "angry": "ANGRY",
            
            # Thank you phrase
            "thank": "THANK",
            "thanks": "THANK-YOU",
            
            # Question words
            "what": "WHAT",
            "where": "WHERE",
            "when": "WHEN",
            "who": "WHO",
            "why": "WHY",
            "how": "HOW",
            "which": "WHICH",
            
            # Numbers
            "one": "ONE",
            "two": "TWO",
            "three": "THREE",
            "four": "FOUR",
            "five": "FIVE",
            "six": "SIX",
            "seven": "SEVEN",
            "eight": "EIGHT",
            "nine": "NINE",
            "ten": "TEN",
            
            # Time
            "today": "TODAY",
            "tomorrow": "TOMORROW",
            "yesterday": "YESTERDAY",
            "now": "NOW",
            "later": "LATER",
            "morning": "MORNING",
            "afternoon": "AFTERNOON",
            "evening": "EVENING",
            "night": "NIGHT",
            "day": "DAY",
            "week": "WEEK",
            "month": "MONTH",
            "year": "YEAR",
            
            # Common adjectives
            "big": "BIG",
            "small": "SMALL",
            "hot": "HOT",
            "cold": "COLD",
            "new": "NEW",
            "old": "OLD",
            "young": "YOUNG",
            "fast": "FAST",
            "slow": "SLOW",
            "easy": "EASY",
            "hard": "HARD",
            "difficult": "HARD",
            
            # Others
            "all": "ALL",
            "some": "SOME",
            "many": "MANY",
            "much": "MANY",
            "more": "MORE",
            "less": "LESS",
            "to": "TO",
            "for": "FOR",
            "with": "WITH",
            "from": "FROM",
            "in": "IN",
            "on": "ON",
            "at": "AT",
            "by": "BY",
            "and": "AND",
            "or": "OR",
            "but": "BUT",
            "not": "NOT",
        }
        
        # Multi-word phrases
        self.phrase_to_gloss = {
            "thank you": "THANK-YOU",
            "thank-you": "THANK-YOU",
            "good morning": "GOOD-MORNING",
            "good night": "GOOD-NIGHT",
            "good afternoon": "GOOD-AFTERNOON",
            "good evening": "GOOD-EVENING",
            "how are you": "HOW YOU",
            "nice to meet you": "NICE MEET YOU",
            "see you": "SEE YOU",
            "i love you": "I LOVE YOU",
        }
    
    def preprocess_text(self, text: str) -> str:
        """Clean and normalize input text"""
        # Convert to lowercase
        text = text.lower()
        # Remove extra spaces
        text = ' '.join(text.split())
        # Remove punctuation except hyphens
        text = re.sub(r'[^\w\s-]', '', text)
        return text
    
    def convert_to_gloss(self, text: str) -> List[str]:
        """
        Convert natural language text to sign language glosses
        
        Args:
            text: Input text in natural language
            
        Returns:
            List of gloss tokens
        """
        # Preprocess
        text = self.preprocess_text(text)
        
        # Check for multi-word phrases first
        for phrase, gloss in self.phrase_to_gloss.items():
            if phrase in text:
                text = text.replace(phrase, f"__{gloss}__")
        
        # Split into words
        words = text.split()
        
        # Convert each word to gloss
        glosses = []
        for word in words:
            # Handle phrase markers
            if word.startswith("__") and word.endswith("__"):
                gloss = word.strip("_")
                glosses.append(gloss)
            elif word in self.word_to_gloss:
                glosses.append(self.word_to_gloss[word])
            else:
                # Unknown words - convert to uppercase as gloss
                glosses.append(word.upper())
        
        return glosses
    
    def add_custom_mapping(self, word: str, gloss: str):
        """Add a custom word-to-gloss mapping"""
        self.word_to_gloss[word.lower()] = gloss
    
    def get_gloss_string(self, text: str) -> str:
        """Convert text to space-separated gloss string"""
        glosses = self.convert_to_gloss(text)
        return ' '.join(glosses)


# Global instance
_converter = None

def get_text_to_gloss_converter() -> TextToGlossConverter:
    """Get or create global converter instance"""
    global _converter
    if _converter is None:
        _converter = TextToGlossConverter()
    return _converter

