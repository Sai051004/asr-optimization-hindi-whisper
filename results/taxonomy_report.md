# Error Taxonomy Real-World Analysis

Based on the 25 systematically extracted error samples, the following categories have been explicitly formulated:

### 1. English Code-Switching & Phonetic Translation
ASR routinely fails to uniformly transcribe English loanwords ('कंप्यूटर' vs 'कमप्यूटर'). The Vowel lengths drift drastically during native transcription.

### 2. Digit Translation Mismatches
Digits inherently yield higher WER since Whisper sometimes outputs textual numeric equivalents (पचास) while the reference expects strings (50). Fixed by Q2 Numeric Normalizer.

### 3. Sibilant & Aspiration Shifts
Hindi phonology relies heavily on aspiration (घ vs ग) and sibilants (श vs ष vs स). The raw Whisper outputs consistently dropped minimal pairs resulting in massive dictionary misses.

