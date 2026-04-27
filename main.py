from preprocessing import preprocess, split_sentences
from kmp import kmp_search
from ai_model import similarity

# Load files
with open("doc1.txt", "r", encoding="utf-8") as f:
    doc1 = preprocess(f.read())

with open("doc2.txt", "r", encoding="utf-8") as f:
    doc2 = preprocess(f.read())

# Split into sentences
sentences1 = split_sentences(doc1)
sentences2 = split_sentences(doc2)

exact_matches = 0
semantic_matches = 0

print("\n--- Plagiarism Report ---\n")

for s1 in sentences1:
    found_exact = False

    # 🔍 Check exact match (KMP)
    if kmp_search(doc2, s1):
        print(f"[EXACT MATCH] {s1}")
        exact_matches += 1
        found_exact = True

    # 🤖 If not exact, check semantic similarity
    if not found_exact:
        found_semantic = False

        for s2 in sentences2:
            sim = similarity(s1, s2)

            if sim > 0.75:
                print(f"[SIMILAR] {s1}  (score: {round(sim,2)})")
                semantic_matches += 1
                found_semantic = True
                break

        if not found_semantic:
            print(f"[NO MATCH] {s1}")

# 📊 Final Score
total = len(sentences1)

score = ((exact_matches * 1.0) + (semantic_matches * 0.7)) / total * 100

print("\n--- Summary ---")
print("Exact Matches:", exact_matches)
print("Semantic Matches:", semantic_matches)
print("Total Sentences:", total)
print("Final Plagiarism %:", round(score, 2))