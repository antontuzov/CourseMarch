"""
Natural Language Processing (NLP) Implementation with Python
Week 10: Natural Language Processing
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import re
import ssl

# Handle SSL certificate issues for NLTK downloads
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# Import NLTK with error handling
nltk_available = False
nltk_data_available = False
nltk = None
stopwords = None
word_tokenize = None
PorterStemmer = None

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    from nltk.stem import PorterStemmer
    nltk_available = True
    
    # Try to download required NLTK data
    try:
        nltk.data.find('tokenizers/punkt')
        nltk.data.find('tokenizers/punkt_tab')
        nltk.data.find('corpora/stopwords')
        nltk_data_available = True
    except LookupError:
        # If data not found, try to download it
        try:
            nltk.download('punkt', quiet=True)
            nltk.download('punkt_tab', quiet=True)
            nltk.download('stopwords', quiet=True)
            nltk_data_available = True
        except Exception as e:
            print(f"Warning: Could not download NLTK data: {e}")
            nltk_data_available = False
    except Exception as e:
        print(f"Warning: Error checking NLTK data: {e}")
        nltk_data_available = False
            
except ImportError as e:
    print(f"Warning: NLTK not installed. Some functionality may be limited: {e}")


class TextPreprocessor:
    """Text preprocessing utilities"""
    
    def __init__(self):
        if nltk_available and nltk_data_available and stopwords is not None:
            try:
                self.stop_words = set(stopwords.words('english'))
                self.stemmer = PorterStemmer() if PorterStemmer is not None else None
            except Exception:
                # Fallback if there's an issue with NLTK data
                self.stop_words = set(['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'])
                self.stemmer = None
        else:
            # Fallback implementations if NLTK is not available
            self.stop_words = set(['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'])
            self.stemmer = None
    
    def to_lowercase(self, text):
        """Convert text to lowercase"""
        return text.lower()
    
    def remove_punctuation(self, text):
        """Remove punctuation from text"""
        return re.sub(r'[^\w\s]', '', text)
    
    def tokenize(self, text):
        """Tokenize text into words"""
        if nltk_available and nltk_data_available and word_tokenize is not None:
            try:
                return word_tokenize(text)
            except Exception:
                # Fallback tokenization
                return text.split()
        else:
            # Simple fallback tokenization
            return text.split()
    
    def remove_stopwords(self, tokens):
        """Remove stop words from tokens"""
        return [token for token in tokens if token not in self.stop_words]
    
    def stem_tokens(self, tokens):
        """Stem tokens"""
        if self.stemmer:
            try:
                return [self.stemmer.stem(token) for token in tokens]
            except Exception:
                # Return tokens unchanged if stemming fails
                return tokens
        else:
            # No stemming if NLTK is not available
            return tokens
    
    def preprocess(self, text):
        """Complete preprocessing pipeline"""
        processed = self.to_lowercase(text)
        processed = self.remove_punctuation(processed)
        tokens = self.tokenize(processed)
        tokens = self.remove_stopwords(tokens)
        tokens = self.stem_tokens(tokens)
        return tokens


class SimpleNLP:
    """Simple NLP operations"""
    
    def __init__(self):
        self.preprocessor = TextPreprocessor()
    
    def create_vocabulary(self, documents):
        """Create vocabulary from documents"""
        vocabulary = set()
        for doc in documents:
            tokens = self.preprocessor.preprocess(doc)
            vocabulary.update(tokens)
        return sorted(list(vocabulary))
    
    def term_frequency(self, term, document):
        """Calculate term frequency"""
        tokens = self.preprocessor.preprocess(document)
        if not tokens:
            return 0
        return tokens.count(term) / len(tokens)
    
    def inverse_document_frequency(self, term, documents):
        """Calculate inverse document frequency"""
        documents_with_term = sum(1 for doc in documents if term in self.preprocessor.preprocess(doc))
        if documents_with_term == 0:
            return 0
        return np.log(len(documents) / documents_with_term)
    
    def tfidf(self, term, document, documents):
        """Calculate TF-IDF"""
        tf = self.term_frequency(term, document)
        idf = self.inverse_document_frequency(term, documents)
        return tf * idf
    
    def tfidf_vector(self, document, vocabulary, documents):
        """Create TF-IDF vector for a document"""
        return [self.tfidf(term, document, documents) for term in vocabulary]
    
    def cosine_similarity(self, vec1, vec2):
        """Calculate cosine similarity between two vectors"""
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0
        
        return dot_product / (norm1 * norm2)
    
    def find_similar_documents(self, query, documents, top_k=5):
        """Find similar documents using TF-IDF and cosine similarity"""
        # Create vocabulary
        vocabulary = self.create_vocabulary(documents + [query])
        
        # Calculate TF-IDF vectors
        query_vector = self.tfidf_vector(query, vocabulary, documents)
        doc_vectors = [self.tfidf_vector(doc, vocabulary, documents) for doc in documents]
        
        # Calculate similarities
        similarities = []
        for i, vec in enumerate(doc_vectors):
            sim = self.cosine_similarity(query_vector, vec)
            similarities.append((i, sim))
        
        # Sort by similarity and return top K
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]


class NgramModel:
    """N-gram language model"""
    
    def __init__(self, n=2):
        self.n = n
        self.ngrams = {}
        self.vocabulary = set()
    
    def create_ngrams(self, text):
        """Create n-grams from text"""
        preprocessor = TextPreprocessor()
        tokens = preprocessor.preprocess(text)
        self.vocabulary.update(tokens)
        
        # Create n-grams
        ngrams = []
        for i in range(len(tokens) - self.n + 1):
            ngram = tuple(tokens[i:i + self.n])
            ngrams.append(ngram)
        
        return ngrams
    
    def train(self, texts):
        """Train the model"""
        # Reset model
        self.ngrams = {}
        self.vocabulary = set()
        
        # Process all texts
        for text in texts:
            ngrams = self.create_ngrams(text)
            
            # Count n-grams
            for ngram in ngrams:
                context = ngram[:-1]
                next_word = ngram[-1]
                
                if context not in self.ngrams:
                    self.ngrams[context] = {}
                
                if next_word not in self.ngrams[context]:
                    self.ngrams[context][next_word] = 0
                
                self.ngrams[context][next_word] += 1
    
    def get_next_word_probabilities(self, context):
        """Get probability distribution for next word"""
        preprocessor = TextPreprocessor()
        context_tokens = preprocessor.preprocess(context)
        context_tuple = tuple(context_tokens[-(self.n-1):])
        
        if context_tuple not in self.ngrams:
            # Return uniform distribution over vocabulary
            uniform_prob = 1.0 / len(self.vocabulary) if self.vocabulary else 0
            return {word: uniform_prob for word in self.vocabulary}
        
        # Calculate probabilities
        context_dict = self.ngrams[context_tuple]
        total = sum(context_dict.values())
        probabilities = {word: count / total for word, count in context_dict.items()}
        
        # Add unseen words with small probability
        unseen_prob = 0.01
        for word in self.vocabulary:
            if word not in probabilities:
                probabilities[word] = unseen_prob
        
        return probabilities


def generate_text_data(n_samples=100):
    """Generate sample text data"""
    texts = [
        "The quick brown fox jumps over the lazy dog",
        "Machine learning is a subset of artificial intelligence",
        "Natural language processing helps computers understand human language",
        "Deep learning models use neural networks with multiple layers",
        "Data science combines statistics programming and domain expertise",
        "Python is a popular programming language for machine learning",
        "TensorFlow and PyTorch are popular deep learning frameworks",
        "Computer vision enables machines to interpret visual information",
        "Reinforcement learning trains agents through rewards and penalties",
        "Neural networks are inspired by the human brain structure"
    ]
    
    # Expand dataset by adding variations
    expanded_texts = []
    for i in range(n_samples):
        base_text = texts[i % len(texts)]
        # Add some noise/variation
        variation = base_text + " " + ("indeed" if i % 2 == 0 else "certainly")
        expanded_texts.append(variation)
    
    return expanded_texts


class NLPDemo:
    """NLP demonstrations"""
    
    @staticmethod
    def text_preprocessing():
        """Demonstrate text preprocessing"""
        print("Text Preprocessing Example:")
        print("-" * 25)
        
        # Sample text
        text = "The Quick Brown Fox Jumps Over the Lazy Dog!"
        print(f"Original text: '{text}'")
        
        # Preprocess
        preprocessor = TextPreprocessor()
        
        lower_text = preprocessor.to_lowercase(text)
        print(f"Lowercase: '{lower_text}'")
        
        no_punct_text = preprocessor.remove_punctuation(lower_text)
        print(f"No punctuation: '{no_punct_text}'")
        
        tokens = preprocessor.tokenize(no_punct_text)
        print(f"Tokens: {tokens}")
        
        no_stop_words = preprocessor.remove_stopwords(tokens)
        print(f"No stop words: {no_stop_words}")
        
        stemmed = preprocessor.stem_tokens(no_stop_words)
        print(f"Stemmed: {stemmed}")
        
        fully_processed = preprocessor.preprocess(text)
        print(f"Fully processed: {fully_processed}")
    
    @staticmethod
    def simple_nlp_operations():
        """Demonstrate simple NLP operations"""
        print("\n\nSimple NLP Operations:")
        print("-" * 20)
        
        # Sample documents
        documents = [
            "The cat sat on the mat",
            "The dog ran in the park",
            "Cats and dogs are pets"
        ]
        
        nlp = SimpleNLP()
        
        # Create vocabulary
        vocabulary = nlp.create_vocabulary(documents)
        print(f"Vocabulary: {vocabulary}")
        
        # TF-IDF example
        tfidf_vector = nlp.tfidf_vector(documents[0], vocabulary, documents)
        print(f"\nTF-IDF vector for '{documents[0]}':")
        print(f"  {tfidf_vector}")
        
        # Similarity search
        query = "The cat in the park"
        similarities = nlp.find_similar_documents(query, documents, 3)
        print(f"\nSimilar documents to '{query}':")
        for i, (index, similarity) in enumerate(similarities):
            print(f"  {i+1}. '{documents[index]}' (similarity: {similarity:.4f})")
    
    @staticmethod
    def ngram_model():
        """Demonstrate n-gram model"""
        print("\n\nN-gram Language Model:")
        print("-" * 20)
        
        # Generate sample data
        texts = generate_text_data(20)
        print(f"Generated {len(texts)} training texts")
        
        # Create and train model
        ngram_model = NgramModel(n=3)  # Trigram model
        print("Training trigram model...")
        ngram_model.train(texts)
        
        print(f"Vocabulary size: {len(ngram_model.vocabulary)}")
        print(f"Number of contexts: {len(ngram_model.ngrams)}")
        
        # Show next word probabilities
        context = "machine learning"
        probabilities = ngram_model.get_next_word_probabilities(context)
        print(f"\nNext word probabilities after '{context}':")
        sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)[:5]
        for word, prob in sorted_probs:
            print(f"  {word}: {prob:.4f}")


def demonstrate_nlp():
    """Demonstrate NLP concepts"""
    # Text preprocessing
    NLPDemo.text_preprocessing()
    
    # Simple NLP operations
    NLPDemo.simple_nlp_operations()
    
    # N-gram model
    NLPDemo.ngram_model()


if __name__ == "__main__":
    demonstrate_nlp()