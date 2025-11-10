// Sentiment Analysis Implementation in JavaScript
// Week 10: Natural Language Processing

class SentimentAnalyzer {
  constructor() {
    // Sentiment lexicon (word -> sentiment score)
    this.lexicon = {
      // Positive words
      'good': 0.5, 'great': 0.8, 'excellent': 0.9, 'amazing': 0.9, 'wonderful': 0.8,
      'fantastic': 0.9, 'awesome': 0.9, 'brilliant': 0.8, 'outstanding': 0.8, 'perfect': 1.0,
      'love': 0.8, 'like': 0.4, 'enjoy': 0.6, 'happy': 0.7, 'pleased': 0.6,
      'satisfied': 0.6, 'delighted': 0.8, 'thrilled': 0.9, 'excited': 0.7, 'glad': 0.5,
      
      // Negative words
      'bad': -0.5, 'terrible': -0.8, 'awful': -0.9, 'horrible': -0.9, 'disgusting': -0.9,
      'hate': -0.8, 'dislike': -0.4, 'angry': -0.7, 'frustrated': -0.6, 'annoyed': -0.5,
      'sad': -0.6, 'upset': -0.6, 'disappointed': -0.7, 'worried': -0.5, 'stressed': -0.6,
      'boring': -0.4, 'bored': -0.3, 'tired': -0.3, 'exhausted': -0.6, 'confused': -0.4,
      
      // Neutral words with intensity modifiers
      'very': 0.3, 'really': 0.3, 'extremely': 0.5, 'quite': 0.2, 'rather': 0.1,
      'not': -0.5, 'no': -0.4, 'never': -0.6, 'nothing': -0.4, 'nowhere': -0.3
    };
    
    // Negation words
    this.negations = new Set(['not', 'no', 'never', 'nothing', 'nowhere', 'neither', 'nor']);
    
    // Intensifiers
    this.intensifiers = new Set(['very', 'really', 'extremely', 'quite', 'rather', 'absolutely', 'completely']);
  }

  // Preprocess text
  preprocess(text) {
    // Convert to lowercase
    text = text.toLowerCase();
    
    // Remove punctuation but keep apostrophes for contractions
    text = text.replace(/[^\w\s']|_/g, " ").replace(/\s+/g, " ");
    
    // Tokenize
    const tokens = text.trim().split(/\s+/).filter(token => token.length > 0);
    
    return tokens;
  }

  // Calculate sentiment score for a single word
  getWordSentiment(word) {
    return this.lexicon[word] || 0;
  }

  // Simple bag-of-words sentiment analysis
  analyzeSimple(text) {
    const tokens = this.preprocess(text);
    let score = 0;
    let wordCount = 0;
    
    for (const token of tokens) {
      const wordScore = this.getWordSentiment(token);
      if (wordScore !== 0) {
        score += wordScore;
        wordCount++;
      }
    }
    
    // Normalize score
    const normalizedScore = wordCount > 0 ? score / wordCount : 0;
    
    // Classify sentiment
    let sentiment;
    if (normalizedScore > 0.1) {
      sentiment = 'positive';
    } else if (normalizedScore < -0.1) {
      sentiment = 'negative';
    } else {
      sentiment = 'neutral';
    }
    
    return {
      score: normalizedScore,
      sentiment: sentiment,
      magnitude: Math.abs(normalizedScore)
    };
  }

  // Context-aware sentiment analysis with negation handling
  analyzeWithContext(text) {
    const tokens = this.preprocess(text);
    let score = 0;
    let wordCount = 0;
    let negationActive = false;
    let intensifierActive = false;
    
    for (let i = 0; i < tokens.length; i++) {
      const token = tokens[i];
      
      // Check for negation
      if (this.negations.has(token)) {
        negationActive = true;
        continue;
      }
      
      // Check for intensifier
      if (this.intensifiers.has(token)) {
        intensifierActive = true;
        continue;
      }
      
      // Get word sentiment
      let wordScore = this.getWordSentiment(token);
      
      if (wordScore !== 0) {
        // Apply negation
        if (negationActive) {
          wordScore = -wordScore;
        }
        
        // Apply intensifier
        if (intensifierActive) {
          wordScore *= 1.5;
        }
        
        score += wordScore;
        wordCount++;
      }
      
      // Reset context flags after processing a sentiment word
      if (wordScore !== 0) {
        negationActive = false;
        intensifierActive = false;
      }
      
      // Reset context flags after a few words (simple window approach)
      if (i > 0 && (this.negations.has(tokens[i-1]) || this.intensifiers.has(tokens[i-1]))) {
        // Keep context active for one more word
      } else if (i > 1 && (this.negations.has(tokens[i-2]) || this.intensifiers.has(tokens[i-2]))) {
        negationActive = false;
        intensifierActive = false;
      }
    }
    
    // Normalize score
    const normalizedScore = wordCount > 0 ? score / wordCount : 0;
    
    // Classify sentiment
    let sentiment;
    if (normalizedScore > 0.1) {
      sentiment = 'positive';
    } else if (normalizedScore < -0.1) {
      sentiment = 'negative';
    } else {
      sentiment = 'neutral';
    }
    
    return {
      score: normalizedScore,
      sentiment: sentiment,
      magnitude: Math.abs(normalizedScore),
      wordCount: wordCount
    };
  }

  // Analyze sentiment with detailed breakdown
  analyzeDetailed(text) {
    const tokens = this.preprocess(text);
    const positiveWords = [];
    const negativeWords = [];
    let score = 0;
    let negationActive = false;
    let intensifierActive = false;
    
    for (let i = 0; i < tokens.length; i++) {
      const token = tokens[i];
      
      // Check for negation
      if (this.negations.has(token)) {
        negationActive = true;
        continue;
      }
      
      // Check for intensifier
      if (this.intensifiers.has(token)) {
        intensifierActive = true;
        continue;
      }
      
      // Get word sentiment
      let wordScore = this.getWordSentiment(token);
      
      if (wordScore !== 0) {
        // Apply negation
        if (negationActive) {
          wordScore = -wordScore;
        }
        
        // Apply intensifier
        if (intensifierActive) {
          wordScore *= 1.5;
        }
        
        score += wordScore;
        
        // Categorize words
        if (wordScore > 0) {
          positiveWords.push({ word: token, score: wordScore });
        } else if (wordScore < 0) {
          negativeWords.push({ word: token, score: Math.abs(wordScore) });
        }
      }
      
      // Reset context flags after processing a sentiment word
      if (wordScore !== 0) {
        negationActive = false;
        intensifierActive = false;
      }
    }
    
    // Normalize score
    const wordCount = positiveWords.length + negativeWords.length;
    const normalizedScore = wordCount > 0 ? score / wordCount : 0;
    
    // Classify sentiment
    let sentiment;
    if (normalizedScore > 0.1) {
      sentiment = 'positive';
    } else if (normalizedScore < -0.1) {
      sentiment = 'negative';
    } else {
      sentiment = 'neutral';
    }
    
    return {
      score: normalizedScore,
      sentiment: sentiment,
      magnitude: Math.abs(normalizedScore),
      positiveWords: positiveWords,
      negativeWords: negativeWords,
      wordCount: wordCount
    };
  }
}

class SentimentClassifier {
  constructor() {
    this.analyzer = new SentimentAnalyzer();
  }

  // Train a simple classifier (for demonstration)
  train(trainingData) {
    // In a real implementation, we would train a model
    // For this example, we'll just use the lexicon-based analyzer
    console.log("Training sentiment classifier...");
    console.log("Using lexicon-based approach for demonstration");
    
    // Evaluate on training data
    const results = trainingData.map(item => {
      const prediction = this.analyzer.analyzeWithContext(item.text);
      return {
        text: item.text,
        actual: item.label,
        predicted: prediction.sentiment,
        score: prediction.score
      };
    });
    
    // Calculate accuracy
    const correct = results.filter(r => r.actual === r.predicted).length;
    const accuracy = correct / results.length;
    
    console.log(`Training accuracy: ${(accuracy * 100).toFixed(2)}%`);
    
    return {
      accuracy: accuracy,
      results: results
    };
  }

  // Predict sentiment for new text
  predict(text) {
    return this.analyzer.analyzeWithContext(text);
  }

  // Predict sentiment for multiple texts
  predictBatch(texts) {
    return texts.map(text => this.predict(text));
  }
}

// Generate sample sentiment data
function generateSentimentData(nSamples = 100) {
  const positiveExamples = [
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
  ];
  
  const negativeExamples = [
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
  ];
  
  const neutralExamples = [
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
  ];
  
  const data = [];
  
  // Add positive examples
  for (let i = 0; i < nSamples / 3; i++) {
    const text = positiveExamples[i % positiveExamples.length];
    data.push({ text: text, label: 'positive' });
  }
  
  // Add negative examples
  for (let i = 0; i < nSamples / 3; i++) {
    const text = negativeExamples[i % negativeExamples.length];
    data.push({ text: text, label: 'negative' });
  }
  
  // Add neutral examples
  for (let i = 0; i < nSamples / 3; i++) {
    const text = neutralExamples[i % neutralExamples.length];
    data.push({ text: text, label: 'neutral' });
  }
  
  // Shuffle data
  for (let i = data.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [data[i], data[j]] = [data[j], data[i]];
  }
  
  return data;
}

// Demonstration of sentiment analysis
function demonstrateSentiment() {
  console.log("Sentiment Analysis Implementation in JavaScript");
  console.log("========================================");

  // Generate sample data
  console.log("\n1. Generating sample sentiment data...");
  const trainingData = generateSentimentData(100);
  console.log(`Generated ${trainingData.length} training samples`);
  
  // Show sample data
  console.log("\nSample training data:");
  for (let i = 0; i < 3; i++) {
    console.log(`  ${i+1}. "${trainingData[i].text}" -> ${trainingData[i].label}`);
  }
  
  // Create sentiment analyzer
  console.log("\n2. Creating sentiment analyzer...");
  const analyzer = new SentimentAnalyzer();
  
  // Test simple analysis
  console.log("\n3. Simple Sentiment Analysis:");
  const testTexts = [
    "I love this amazing product!",
    "This is terrible and I hate it",
    "It's okay, nothing special",
    "Not bad, actually quite good",
    "Extremely disappointed with this purchase"
  ];
  
  testTexts.forEach((text, index) => {
    const result = analyzer.analyzeSimple(text);
    console.log(`  ${index+1}. "${text}"`);
    console.log(`     Score: ${result.score.toFixed(4)}, Sentiment: ${result.sentiment}`);
  });
  
  // Test context-aware analysis
  console.log("\n4. Context-Aware Sentiment Analysis:");
  testTexts.forEach((text, index) => {
    const result = analyzer.analyzeWithContext(text);
    console.log(`  ${index+1}. "${text}"`);
    console.log(`     Score: ${result.score.toFixed(4)}, Sentiment: ${result.sentiment}, Words: ${result.wordCount}`);
  });
  
  // Test detailed analysis
  console.log("\n5. Detailed Sentiment Analysis:");
  const detailedText = "I'm not very happy with this product, it's really disappointing";
  const detailedResult = analyzer.analyzeDetailed(detailedText);
  console.log(`  Text: "${detailedText}"`);
  console.log(`  Score: ${detailedResult.score.toFixed(4)}, Sentiment: ${detailedResult.sentiment}`);
  console.log(`  Positive words: [${detailedResult.positiveWords.map(w => `${w.word}(${w.score.toFixed(2)})`).join(', ')}]`);
  console.log(`  Negative words: [${detailedResult.negativeWords.map(w => `${w.word}(${w.score.toFixed(2)})`).join(', ')}]`);
  
  // Create and train classifier
  console.log("\n6. Training Sentiment Classifier:");
  const classifier = new SentimentClassifier();
  const trainingResult = classifier.train(trainingData.slice(0, 50));
  
  // Test classifier predictions
  console.log("\n7. Testing Classifier Predictions:");
  const testExamples = [
    "This product is absolutely wonderful!",
    "I'm so frustrated with this terrible service",
    "It's an average product, does what it's supposed to do"
  ];
  
  testExamples.forEach((text, index) => {
    const prediction = classifier.predict(text);
    console.log(`  ${index+1}. "${text}"`);
    console.log(`     Predicted: ${prediction.sentiment} (score: ${prediction.score.toFixed(4)})`);
  });
  
  // Batch prediction
  console.log("\n8. Batch Prediction:");
  const batchResults = classifier.predictBatch(testExamples);
  console.log(`  Processed ${batchResults.length} texts in batch`);
  batchResults.forEach((result, index) => {
    console.log(`     ${index+1}. ${result.sentiment} (${result.score.toFixed(4)})`);
  });
  
  // Performance comparison
  console.log("\n9. Performance Comparison:");
  const comparisonTexts = [
    "I love this product, it's amazing!",
    "This is not good, I hate it",
    "It's okay, nothing special",
    "Not bad, but could be better"
  ];
  
  comparisonTexts.forEach((text, index) => {
    const simple = analyzer.analyzeSimple(text);
    const context = analyzer.analyzeWithContext(text);
    console.log(`  ${index+1}. "${text}"`);
    console.log(`     Simple: ${simple.sentiment} (${simple.score.toFixed(4)})`);
    console.log(`     Context: ${context.sentiment} (${context.score.toFixed(4)})`);
  });
}

// Run demonstrations if this file is executed directly
if (typeof require !== 'undefined' && require.main === module) {
  demonstrateSentiment();
}

// Export for use in other modules
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { SentimentAnalyzer, SentimentClassifier, generateSentimentData };
}