# preprocess.py
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Download delle risorse NLTK (se non già fatto)
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
except:
    pass

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_resume(text):
    """Pulisce un CV in modo approfondito usando solo NLTK"""
    if not isinstance(text, str):
        return ""
    
    # Converti in lowercase
    text = text.lower()
    
    # Rimuovi URL
    text = re.sub(r'http\S+', '', text)
    
    # Rimuovi email
    text = re.sub(r'\S+@\S+', '', text)
    
    # Rimuovi caratteri speciali ma mantieni le parole composte
    text = re.sub(r'[^a-zA-Z\s\-]', ' ', text)
    
    # Sostituisci alcuni separatori
    text = text.replace('/', ' ')
    text = text.replace('-', ' ')
    
    # Rimuovi spazi multipli
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Tokenizzazione
    tokens = word_tokenize(text)
    
    # Rimuovi stopwords e lemmatizza
    cleaned_tokens = []
    for token in tokens:
        if token not in stop_words and len(token) > 2 and token.isalpha():
            cleaned_tokens.append(lemmatizer.lemmatize(token))
    
    return " ".join(cleaned_tokens)

