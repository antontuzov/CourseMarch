"""
Sentiment Analysis Implementation with Python
Week 10: Natural Language Processing
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from collections import Counter
import re


class SentimentLexicon:
    """Sentiment lexicon with word scores"""
    
    def __init__(self):
        # Positive words
        self.positive_words = {
            'good': 0.5, 'great': 0.8, 'excellent': 0.9, 'amazing': 0.9, 'wonderful': 0.8,
            'fantastic': 0.9, 'awesome': 0.9, 'brilliant': 0.8, 'outstanding': 0.8, 'perfect': 1.0,
            'love': 0.8, 'like': 0.4, 'enjoy': 0.6, 'happy': 0.7, 'pleased': 0.6,
            'satisfied': 0.6, 'delighted': 0.8, 'thrilled': 0.9, 'excited': 0.7, 'glad': 0.5
        }
        
        # Negative words
        self.negative_words = {
            'bad': -0.5, 'terrible': -0.8, 'awful': -0.9, 'horrible': -0.9, 'disgusting': -0.9,
            'hate': -0.8, 'dislike': -0.4, 'angry': -0.7, 'frustrated': -0.6, 'annoyed': -0.5,
            'sad': -0.6, 'upset': -0.6, 'disappointed': -0.7, 'worried': -0.5, 'stressed': -0.6,
            'boring': -0.4, 'bored': -0.3, 'tired': -0.3, 'exhausted': -0.6, 'confused': -0.4
        }
        
        # Negation words
        self.negations = {'not', 'no', 'never', 'nothing', 'nowhere', 'neither', 'nor'}
        
        # Intensifiers
        self.intensifiers = {'very', 'really', 'extremely', 'quite', 'rather', 'absolutely', 'completely'}
        
        # Combine all words
        self.lexicon = {**self.positive_words, **self.negative_words}
    
    def get_word_sentiment(self, word):
        """Get sentiment score for a word"""
        return self.lexicon.get(word.lower(), 0)


class LexiconBasedSentimentAnalyzer:
    """Lexicon-based sentiment analyzer"""
    
    def __init__(self):
        self.lexicon = SentimentLexicon()
    
    def preprocess(self, text):
        """Preprocess text"""
        # Convert to lowercase
        text = text.lower()
        
        # Remove punctuation but keep apostrophes
        text = re.sub(r'[^\w\s\']', ' ', text)
        
        # Tokenize (simple split for now)
        tokens = text.split()
        
        return tokens
    
    def analyze_simple(self, text):
        """Simple sentiment analysis"""
        tokens = self.preprocess(text)
        score = 0
        word_count = 0
        
        for token in tokens:
            word_score = self.lexicon.get_word_sentiment(token)
            if word_score != 0:
                score += word_score
                word_count += 1
        
        # Normalize score
        normalized_score = score / word_count if word_count > 0 else 0
        
        # Classify sentiment
        if normalized_score > 0.1:
            sentiment = 'positive'
        elif normalized_score < -0.1:
            sentiment = 'negative'
        else:
            sentiment = 'neutral'
        
        return {
            'score': normalized_score,
            'sentiment': sentiment,
            'magnitude': abs(normalized_score)
        }
    
    def analyze_with_context(self, text):
        """Context-aware sentiment analysis with negation handling"""
        tokens = self.preprocess(text)
        score = 0
        word_count = 0
        negation_active = False
        intensifier_active = False
        
        for i, token in enumerate(tokens):
            # Check for negation
            if token in self.lexicon.negations:
                negation_active = True
                continue
            
            # Check for intensifier
            if token in self.lexicon.intensifiers:
                intensifier_active = True
                continue
            
            # Get word sentiment
            word_score = self.lexicon.get_word_sentiment(token)
            
            if word_score != 0:
                # Apply negation
                if negation_active:
                    word_score = -word_score
                
                # Apply intensifier
                if intensifier_active:
                    word_score *= 1.5
                
                score += word_score
                word_count += 1
            
            # Reset context flags after processing a sentiment word
            if word_score != 0:
                negation_active = False
                intensifier_active = False
        
        # Normalize score
        normalized_score = score / word_count if word_count > 0 else 0
        
        # Classify sentiment
        if normalized_score > 0.1:
            sentiment = 'positive'
        elif normalized_score < -0.1:
            sentiment = 'negative'
        else:
            sentiment = 'neutral'
        
        return {
            'score': normalized_score,
            'sentiment': sentiment,
            'magnitude': abs(normalized_score),
            'word_count': word_count
        }


class MLBasedSentimentClassifier:
    """Machine learning based sentiment classifier"""
    
    def __init__(self):
        # Create pipeline with TF-IDF and Naive Bayes
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=5000, stop_words='english')),
            ('classifier', MultinomialNB())
        ])
    
    def train(self, texts, labels):
        """Train the classifier"""
        self.pipeline.fit(texts, labels)
    
    def predict(self, texts):
        """Predict sentiment for texts"""
        return self.pipeline.predict(texts)
    
    def predict_proba(self, texts):
        """Predict sentiment probabilities"""
        return self.pipeline.predict_proba(texts)
    
    def evaluate(self, texts, labels):
        """Evaluate the classifier"""
        predictions = self.pipeline.predict(texts)
        accuracy = accuracy_score(labels, predictions)
        report = classification_report(labels, predictions)
        return accuracy, report


def generate_sentiment_data(n_samples=100):
    """Generate sample sentiment data"""
    positive_examples = [
        "I love this product, it's amazing!",
        "This is fantastic, I'm so happy with it",
        "Excellent quality, highly recommend",
        "Great service, very satisfied",
        "Wonderful experience, will buy again",
        "Perfect for my needs, absolutely love it",
        "Outstanding performance, exceeded expectations",
        "Brilliant design, works perfectly",
        "Delighted with the results, very pleased",
        "Thrilled with this purchase, fantastic value"
    ]
    
    negative_examples = [
        "I hate this product, it's terrible!",
        "This is awful, I'm so disappointed",
        "Poor quality, would not recommend",
        "Bad service, very unsatisfied",
        "Horrible experience, worst purchase ever",
        "Disgusting product, completely useless",
        "Terrible performance, didn't work at all",
        "Awful design, broke immediately",
        "Frustrated with the results, very upset",
        "Hated this purchase, complete waste of money"
    ]
    
    neutral_examples = [
        "This product is okay, nothing special",
        "It works as expected, average quality",
        "Not bad, not great, just normal",
        "The product is fine, does what it says",
        "Standard product, meets basic requirements",
        "Decent quality, reasonable price",
        "Acceptable performance, nothing remarkable",
        "Ordinary product, does the job",
        "Average experience, no complaints",
        "Typical product, as advertised"
    ]
    
    data = []
    labels = []
    
    # Add positive examples
    for i in range(n_samples // 3):
        text = positive_examples[i % len(positive_examples)]
        data.append(text)
        labels.append('positive')
    
    # Add negative examples
    for i in range(n_samples // 3):
        text = negative_examples[i % len(negative_examples)]
        data.append(text)
        labels.append('negative')
    
    # Add neutral examples
    for i in range(n_samples // 3):
        text = neutral_examples[i % len(neutral_examples)]
        data.append(text)
        labels.append('neutral')
    
    # Shuffle data
    indices = np.random.permutation(len(data))
    data = [data[i] for i in indices]
    labels = [labels[i] for i in indices]
    
    return data, labels


class SentimentDemo:
    """Sentiment analysis demonstrations"""
    
    @staticmethod
    def lexicon_based_analysis():
        """Demonstrate lexicon-based sentiment analysis"""
        print("Lexicon-Based Sentiment Analysis:")
        print("-" * 35)
        
        # Create analyzer
        analyzer = LexiconBasedSentimentAnalyzer()
        
        # Test texts
        test_texts = [
            "I love this amazing product!",
            "This is terrible and I hate it",
            "It's okay, nothing special",
            "Not bad, actually quite good",
            "Extremely disappointed with this purchase"
        ]
        
        print("Simple Analysis:")
        for i, text in enumerate(test_texts, 1):
            result = analyzer.analyze_simple(text)
            print(f"  {i}. '{text}'")
            print(f"     Score: {result['score']:.4f}, Sentiment: {result['sentiment']}")
        
        print("\nContext-Aware Analysis:")
        for i, text in enumerate(test_texts, 1):
            result = analyzer.analyze_with_context(text)
            print(f"  {i}. '{text}'")
            print(f"     Score: {result['score']:.4f}, Sentiment: {result['sentiment']}, Words: {result['word_count']}")
    
    @staticmethod
    def ml_based_classification():
        """Demonstrate ML-based sentiment classification"""
        print("\n\nML-Based Sentiment Classification:")
        print("-" * 35)
        
        # Generate data
        texts, labels = generate_sentiment_data(100)
        print(f"Generated {len(texts)} training samples")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.3, random_state=42)
        print(f"Training samples: {len(X_train)}")
        print(f"Test samples: {len(X_test)}")
        
        # Create and train classifier
        classifier = MLBasedSentimentClassifier()
        print("Training classifier...")
        classifier.train(X_train, y_train)
        
        # Evaluate on training set
        train_accuracy, _ = classifier.evaluate(X_train, y_train)
        print(f"Training accuracy: {train_accuracy:.4f}")
        
        # Evaluate on test set
        test_accuracy, report = classifier.evaluate(X_test, y_test)
        print(f"Test accuracy: {test_accuracy:.4f}")
        
        print("\nClassification Report:")
        print(report)
        
        # Test predictions
        test_examples = [
            "This product is absolutely wonderful!",
            "I'm so frustrated with this terrible service",
            "It's an average product, does what it's supposed to do"
        ]
        
        print("Sample Predictions:")
        predictions = classifier.predict(test_examples)
        probabilities = classifier.predict_proba(test_examples)
        
        for i, (text, pred) in enumerate(zip(test_examples, predictions), 1):
            print(f"  {i}. '{text}'")
            print(f"     Predicted: {pred}")
    
    @staticmethod
    def compare_approaches():
        """Compare lexicon-based and ML-based approaches"""
        print("\n\nComparing Approaches:")
        print("-" * 20)
        
        # Test texts
        test_texts = [
            "I love this product, it's amazing!",
            "This is terrible and I hate it",
            "It's okay, nothing special"
        ]
        
        # Lexicon-based analyzer
        lexicon_analyzer = LexiconBasedSentimentAnalyzer()
        
        # ML-based classifier
        texts, labels = generate_sentiment_data(100)
        X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.2, random_state=42)
        ml_classifier = MLBasedSentimentClassifier()
        ml_classifier.train(X_train, y_train)
        
        print("Comparison Results:")
        for i, text in enumerate(test_texts, 1):
            # Lexicon-based
            lexicon_result = lexicon_analyzer.analyze_with_context(text)
            
            # ML-based
            ml_prediction = ml_classifier.predict([text])[0]
            
            print(f"  {i}. '{text}'")
            print(f"     Lexicon: {lexicon_result['sentiment']} (score: {lexicon_result['score']:.4f})")
            print(f"     ML: {ml_prediction}")


def demonstrate_sentiment():
    """Demonstrate sentiment analysis concepts"""
    # Lexicon-based analysis
    SentimentDemo.lexicon_based_analysis()
    
    # ML-based classification
    SentimentDemo.ml_based_classification()
    
    # Compare approaches
    SentimentDemo.compare_approaches()


if __name__ == "__main__":
    demonstrate_sentiment()