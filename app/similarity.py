from sklearn.metrics.pairwise import cosine_similarity

# Compute cosine similarity between vectors and get the score
def compute_similarity(vectorA, vectorB):
    vectorA = vectorA.reshape(1, -1)
    vectorB = vectorB.reshape(1, -1)
    cosine_sim = cosine_similarity(vectorA, vectorB)[0][0]
    # print(cosine_sim)
    score = round(cosine_sim * 100, 2)
    return score