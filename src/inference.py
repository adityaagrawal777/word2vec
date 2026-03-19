"""
Inference Script
Provides semantic similarity search and vector arithmetic using a trained Word2Vec model.
"""

import sys
from gensim.models import Word2Vec


def find_similar(model: Word2Vec, word: str, topn: int = 5):
    """
    Finds the top-N most semantically similar words to the given word.

    Args:
        model: Trained Word2Vec model.
        word: Target word to find similar words for.
        topn: Number of similar words to return.

    Returns:
        List of (word, similarity_score) tuples.
    """
    word = word.lower().strip()

    if word not in model.wv:
        print(f"  [!] '{word}' is not in the model vocabulary.")
        print(f"  [TIP] Try a more common word from the news domain.\n")
        return None

    results = model.wv.most_similar(word, topn=topn)
    return results


def vector_arithmetic(model: Word2Vec, positive: list, negative: list, topn: int = 5):
    """
    Performs vector arithmetic: result = sum(positive) - sum(negative).
    For example: king - man + woman ≈ queen
        → positive=['king', 'woman'], negative=['man']

    Args:
        model: Trained Word2Vec model.
        positive: Words to add (list of strings).
        negative: Words to subtract (list of strings).
        topn: Number of results to return.

    Returns:
        List of (word, similarity_score) tuples, or None if OOV word found.
    """
    positive = [w.lower().strip() for w in positive]
    negative = [w.lower().strip() for w in negative]

    # Check all words are in vocabulary
    all_words = positive + negative
    for w in all_words:
        if w not in model.wv:
            print(f"  [!] '{w}' is not in the model vocabulary.")
            return None

    results = model.wv.most_similar(positive=positive, negative=negative, topn=topn)
    return results


def display_results(results, header: str = "Results"):
    """Pretty-prints similarity results."""
    if results is None:
        return

    print(f"\n  {header}")
    print(f"  {'─' * 40}")
    for rank, (word, score) in enumerate(results, 1):
        bar = "█" * int(score * 20)
        print(f"  {rank}. {word:<20s}  {score:.4f}  {bar}")
    print()


def parse_arithmetic_expression(expr: str):
    """
    Parses a vector arithmetic expression like 'king - man + woman'.

    Returns:
        Tuple of (positive_words, negative_words).
    """
    positive = []
    negative = []

    # Normalize the expression
    expr = expr.strip().lower()

    # Split by + and - while keeping delimiters
    import re
    tokens = re.split(r"(\s*[+\-]\s*)", expr)

    current_sign = "+"
    for token in tokens:
        token = token.strip()
        if not token:
            continue
        if token in ["+", "-"]:
            current_sign = token
        else:
            if current_sign == "+":
                positive.append(token)
            else:
                negative.append(token)

    return positive, negative


def interactive_mode(model: Word2Vec):
    """
    Launches an interactive CLI for exploring word relationships.
    """
    print("\n" + "=" * 60)
    print("  Word2Vec Interactive Explorer")
    print("=" * 60)
    print(f"  Model vocabulary size: {len(model.wv):,} words")
    print()
    print("  Commands:")
    print("    similar <word>           → Top 5 similar words")
    print("    arithmetic <expression>  → Vector arithmetic")
    print("       e.g., arithmetic king - man + woman")
    print("    vocab <prefix>           → List vocabulary words starting with prefix")
    print("    quit                     → Exit")
    print("=" * 60)

    while True:
        try:
            user_input = input("\n  >> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Goodbye!")
            break

        if not user_input:
            continue

        parts = user_input.split(maxsplit=1)
        command = parts[0].lower()

        if command == "quit" or command == "exit":
            print("  Goodbye!")
            break

        elif command == "similar":
            if len(parts) < 2:
                print("  Usage: similar <word>")
                continue
            word = parts[1].strip()
            results = find_similar(model, word)
            display_results(results, header=f"Top 5 words similar to '{word}'")

        elif command == "arithmetic":
            if len(parts) < 2:
                print("  Usage: arithmetic king - man + woman")
                continue
            expr = parts[1]
            positive, negative = parse_arithmetic_expression(expr)
            if not positive:
                print("  [!] Could not parse expression. Use format: wordA - wordB + wordC")
                continue

            pos_str = " + ".join(positive)
            neg_str = " - ".join(negative) if negative else ""
            expr_display = pos_str + (f" - {neg_str}" if neg_str else "")

            print(f"  Computing: {expr_display}")
            results = vector_arithmetic(model, positive, negative)
            display_results(results, header=f"Results for: {expr_display}")

        elif command == "vocab":
            if len(parts) < 2:
                print("  Usage: vocab <prefix>")
                continue
            prefix = parts[1].strip().lower()
            matches = [w for w in model.wv.index_to_key if w.startswith(prefix)][:20]
            if matches:
                print(f"  Words starting with '{prefix}': {', '.join(matches)}")
            else:
                print(f"  No words found starting with '{prefix}'")

        else:
            print(f"  Unknown command: '{command}'")
            print("  Try: similar, arithmetic, vocab, or quit")


def run_demo(model: Word2Vec):
    """
    Runs a set of predefined demo queries to showcase the model.
    """
    print("\n" + "=" * 60)
    print("  Word2Vec Demo — Semantic Search & Vector Arithmetic")
    print("=" * 60)

    # Demo 1: Similar words
    demo_words = ["market", "president", "game", "technology", "police"]
    print("\n  ── Semantic Similarity Search ──\n")
    for word in demo_words:
        results = find_similar(model, word)
        if results:
            display_results(results, header=f"Top 5 similar to '{word}'")

    # Demo 2: Vector arithmetic
    print("\n  ── Vector Arithmetic ──\n")
    arithmetic_examples = [
        (["king", "woman"], ["man"], "king - man + woman"),
        (["paris", "germany"], ["france"], "paris - france + germany"),
        (["president", "company"], ["country"], "president - country + company"),
    ]

    for positive, negative, description in arithmetic_examples:
        print(f"  Computing: {description}")
        results = vector_arithmetic(model, positive, negative)
        if results:
            display_results(results, header=f"Result: {description}")


if __name__ == "__main__":
    from train import load_model

    model = load_model()

    if len(sys.argv) > 1 and sys.argv[1] == "--demo":
        run_demo(model)
    else:
        interactive_mode(model)
