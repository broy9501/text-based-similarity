from preprocessing import preprocess_text
from similarity import compute_similarity
from vectorizer import vectorize_text, embed_texts
from collections import Counter


def main(text1: str, text2: str, model): 
    # Preprocess and clean the data     
    text1 = preprocess_text(text1)
    text2 = preprocess_text(text2)

    # print("Preprocessed Text 1:", text1)
    # print("\n")
    # print("Preprocessed Text 2:", text2)

    # Check the word frequency and assign the values
    counter1 = Counter(text1.split())
    counter2 = Counter(text2.split())
    # print("Word Frequency Text 1:", counter1)
    # print("Word Frequency Text 2:", counter2)

    words_overlap = {}

    # Words found in both text, add them to the collection
    for word in counter1:
        if word in counter2:
            if counter1[word] > 0 and counter2[word] > 0:
                words_overlap[word] = counter1[word] + counter2[word]
    
    sorted_words = sorted(words_overlap.items(), key=lambda x: x[1], reverse=True)
    words_overlap = dict(sorted_words)

    print("Most overlapping words are:")
    for word in words_overlap:
        print(f"{word}: {words_overlap[word]}")

    # Vectorise the text (for word-to-word) or embed it (for meaning)
    if model == 'tfidf':
        print("Using TF-IDF Vectorizer")
        tfidf_matrix, vectorizer = vectorize_text([text1, text2])
        vectorA = tfidf_matrix[0]
        vectorB = tfidf_matrix[1]
    elif model == 'embedding':
        print("Using Sentence Embeddings")
        embeddings = embed_texts([text1, text2])
        vectorA = embeddings[0]
        vectorB = embeddings[1]
    else:
        raise ValueError("Invalid model type. Choose 'tfidf' or 'embedding'.")

    similarity_score = compute_similarity(vectorA, vectorB)
    print(f"Similarity Score: {similarity_score}")

if __name__ == "__main__":
    file1 = open('tests/input5.txt')
    text1 = file1.read()
    file2 = open('tests/input6.txt')
    text2 = file2.read()

    # text1 = "I love AI!"
    # text2 = "I love Artificial Intelligence!"
    model = 'embedding' # Choose 'tfidf' or 'embedding'
    main(text1, text2, model)
