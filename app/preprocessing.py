import nltk
from nltk import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
import re

nltk.download('punkt')
nltk.download('stopwords')

def preprocess_text(text: str) -> str:
    tokens = sent_tokenize(text)
    # tokens = sent_tokenize("In addition to academic support, technology-based systems assist with student retention and wellbeing.")
    # print(tokens)

    # Tokenize words removing stop words and punctuation
    english_stopwords = set(stopwords.words('english'))
    tokensFinal = [[word for word in word_tokenize(t) if word.lower() not in english_stopwords] for t in tokens]
    without_punctuation = [[re.sub(r'[^\w\s]', '', word) for word in sentence] for sentence in tokensFinal]

    finalList = []

    for x in without_punctuation:
        for y in x:
            if y != '':
                finalList.append(y)
    # print(finalList)
    return ' '.join(finalList)
