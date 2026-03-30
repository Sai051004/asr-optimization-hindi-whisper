import os
import re

HINDI_NUMBERS = {
    '0': 'शून्य', '1': 'एक', '2': 'दो', '3': 'तीन', '4': 'चार', 
    '5': 'पांच', '6': 'छह', '7': 'सात', '8': 'आठ', '9': 'नौ',
    '10': 'दस', '11': 'ग्यारह', '12': 'बारह', '13': 'तेरह', 
    '14': 'चौदह', '15': 'पंद्रह', '16': 'सोलह', '17': 'सत्रह', 
    '18': 'अठारह', '19': 'उन्नीस', '20': 'बीस', '21': 'इक्कीस',
    '30': 'तीस', '40': 'चालीस', '50': 'पचास', '60': 'साठ',
    '70': 'सत्तर', '80': 'अस्सी', '90': 'नब्बे', '100': 'सौ'
}

def convert_number(num_str):
    if num_str in HINDI_NUMBERS:
        return HINDI_NUMBERS[num_str]
    # Simple mapping for unmapped digits
    return " ".join([HINDI_NUMBERS.get(digit, digit) for digit in num_str])

def normalize_numbers(text):
    words = text.split()
    converted_text = []
    for word in words:
        # Strip punctuation to check if digit
        clean_word = re.sub(r'[^\w\s]', '', word)
        if clean_word.isdigit():
            word = word.replace(clean_word, convert_number(clean_word))
        converted_text.append(word)
    return " ".join(converted_text)

EN_HINDI_MAP = set([
    'स्कूल', 'टाइम', 'प्लान', 'क्लास', 'टेस्ट', 'पेपर', 'मैच', 'सिस्टम',
    'मॉडल', 'डेटा', 'बेस', 'कंप्यूटर', 'नंबर', 'ट्रेन'
])

def detect_english_words(text):
    words = text.split()
    tagged = []
    for word in words:
        clean_word = re.sub(r'[^\w\s]', '', word)
        # Check against mapped phonetics or direct english text
        if clean_word in EN_HINDI_MAP or re.match(r'[A-Za-z]+', clean_word):
            word = word.replace(clean_word, f"[EN] {clean_word} [/EN]")
        tagged.append(word)
    return " ".join(tagged)

def process_cleanup(text):
    text = normalize_numbers(text)
    text = detect_english_words(text)
    return text

if __name__ == "__main__":
    test_cases = [
        "मेरी क्लास 10 बजे है।",
        "मुझे 21 सेब चाहिए।",
        "वह स्कूल गया था?",
        "we are testing 5 models."
    ]
    print("Evaluating Cleanup Pipeline (Q2):")
    for t in test_cases:
        print(f"Original: {t}")
        print(f"Cleaned : {process_cleanup(t)}\n")
