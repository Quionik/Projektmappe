import json
import os
import random
from collections import defaultdict

class FiveLetterWordExtractor:
    def __init__(self, input_file: str, output_file: str, levels: int = 5):
        self.input_file = input_file
        self.output_file = output_file
        self.levels = levels  # Anzahl der Schwierigkeitsstufen (1=leicht, levels=schwer)

    def extract(self):
        if not os.path.exists(self.input_file):
            raise FileNotFoundError(f"Eingabedatei nicht gefunden: {self.input_file}")

        with open(self.input_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        # 5-Buchstaben Wörter sammeln
        words_list = []
        for entry in data:
            word = entry.get("word", "").strip()
            freq = entry.get("word_frequency", None)
            if freq is None or len(word) != 5 or not word.isalpha():
                continue
            words_list.append((word.lower(), freq))

        if not words_list:
            print("⚠ Keine passenden 5-Buchstaben-Wörter gefunden.")
            return

        # Frequenzen extrahieren und min/max bestimmen
        freqs = [freq for _, freq in words_list]
        max_freq = max(freqs)
        min_freq = min(freqs)
        range_freq = max_freq - min_freq + 1  # +1 um Division durch 0 zu vermeiden

        # Wörter in Schwierigkeitslevel einteilen (1 = leicht, levels = schwer)
        difficulty_dict = defaultdict(list)
        for word, freq in words_list:
            # Level berechnen: hohe Frequenz → schwerer
            normalized = (freq - min_freq) / range_freq
            level = int(normalized * self.levels)  # 0..levels-1
            level = min(level + 1, self.levels)    # 1..levels
            difficulty_dict[level].append(word)

        # Wörter innerhalb jedes Levels mischen
        for lvl in difficulty_dict:
            random.shuffle(difficulty_dict[lvl])

        # In JSON speichern, sortiert nach Level
        difficulty_sorted = dict(sorted(difficulty_dict.items()))
        with open(self.output_file, "w", encoding="utf-8") as f:
            json.dump(difficulty_sorted, f, ensure_ascii=False, indent=2)

        print(f"✅ {len(words_list)} Wörter gespeichert in {self.output_file}, nach Schwierigkeitsstufe 1-{self.levels} sortiert.")


# Beispielaufruf
if __name__ == "__main__":
    extractor = FiveLetterWordExtractor(
        input_file="WordFilterforWordle/german.json",
        output_file="five_letter_words_by_difficulty.json"
    )
    extractor.extract()
