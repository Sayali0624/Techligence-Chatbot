# translator.py
from langdetect import detect
from deep_translator import GoogleTranslator

def translate_to_english(text):
    detected_lang = detect(text)
    if detected_lang != "en":
        translated_text = GoogleTranslator(source=detected_lang, target='en').translate(text)
        return translated_text, detected_lang
    return text, "en"

def translate_from_english(text, target_lang):
    if target_lang != "en":
        return GoogleTranslator(source='en', target=target_lang).translate(text)
    return text
