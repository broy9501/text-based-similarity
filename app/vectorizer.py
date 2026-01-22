from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer

# Embed or vectorise texts
def embed_texts(texts: list[str]):
    # model_name = "bert-base-nli-mean-tokens"
    model = SentenceTransformer('all-MiniLM-L6-v2')
    # model = SentenceTransformer(model_name)
    # model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(texts)
    return embeddings

def vectorize_text(texts: list[str]):
    tfdidf_vectorizer = TfidfVectorizer()
    tfidf_matrix = tfdidf_vectorizer.fit_transform(texts)
    tfidf_matrix.toarray()
    # print(tfidf_matrix.toarray())
    return tfidf_matrix, tfdidf_vectorizer

