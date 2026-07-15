# Ejemplo mínimo: ROUGE-L sobre dos strings
from rouge_score import RougeScorer
scorer = RougeScorer(["rougeL"], use_stemmer=True)
score = scorer.score("My cats eat the mice", "My cats scare the mice")
print(score["rougeL"].fmeasure)  # ~0.83 (4 de 5 palabras en LCS)