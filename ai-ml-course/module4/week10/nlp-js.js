// Natural Language Processing (NLP) Implementation in JavaScript
// Week 10: Natural Language Processing

class TextPreprocessor {
  constructor() {
    // Common English stop words
    this.stopWords = new Set([
      'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from',
      'has', 'he', 'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the',
      'to', 'was', 'will', 'with', 'i', 'you', 'we', 'they', 'she',
      'him', 'her', 'them', 'this', 'these', 'those', 'am', 'been',
      'have', 'had', 'do', 'does', 'did', 'but', 'or', 'not', 'so',
      'if', 'than', 'when', 'where', 'what', 'who', 'why', 'how'
    ]);
  }

  // Convert text to lowercase
  toLowerCase(text) {
    return text.toLowerCase();
  }

  // Remove punctuation
  removePunctuation(text) {
    return text.replace(/[^\w\s]|_/g, "").replace(/\s+/g, " ");
  }

  // Tokenize text into words
  tokenize(text) {
    return text.trim().split(/\s+/).filter(token => token.length > 0);
  }

  // Remove stop words
  removeStopWords(tokens) {
    return tokens.filter(token => !this.stopWords.has(token.toLowerCase()));
  }

  // Stem words using a simple stemming algorithm
  stem(word) {
    // Simple rule-based stemming
    word = word.toLowerCase();
    
    // Remove common suffixes
    if (word.endsWith('ing')) {
      return word.slice(0, -3);
    } else if (word.endsWith('ed')) {
      return word.slice(0, -2);
    } else if (word.endsWith('ly')) {
      return word.slice(0, -2);
    } else if (word.endsWith('s') && word.length > 3) {
      return word.slice(0, -1);
    } else if (word.endsWith('es') && word.length > 4) {
      return word.slice(0, -2);
    }
    
    return word;
  }

  // Stem all tokens
  stemTokens(tokens) {
    return tokens.map(token => this.stem(token));
  }

  // Complete preprocessing pipeline
  preprocess(text) {
    let processed = this.toLowerCase(text);
    processed = this.removePunctuation(processed);
    let tokens = this.tokenize(processed);
    tokens = this.removeStopWords(tokens);
    tokens = this.stemTokens(tokens);
    return tokens;
  }
}

class SimpleNLP {
  constructor() {
    this.preprocessor = new TextPreprocessor();
  }

  // Calculate term frequency (TF)
  termFrequency(term, document) {
    const tokens = this.preprocessor.preprocess(document);
    const termCount = tokens.filter(token => token === term).length;
    return tokens.length > 0 ? termCount / tokens.length : 0;
  }

  // Calculate inverse document frequency (IDF)
  inverseDocumentFrequency(term, documents) {
    const documentsWithTerm = documents.filter(doc => 
      this.preprocessor.preprocess(doc).includes(term)
    ).length;
    
    if (documentsWithTerm === 0) return 0;
    
    return Math.log(documents.length / documentsWithTerm);
  }

  // Calculate TF-IDF
  tfidf(term, document, documents) {
    const tf = this.termFrequency(term, document);
    const idf = this.inverseDocumentFrequency(term, documents);
    return tf * idf;
  }

  // Create TF-IDF vector for a document
  tfidfVector(document, vocabulary, documents) {
    return vocabulary.map(term => this.tfidf(term, document, documents));
  }

  // Create vocabulary from documents
  createVocabulary(documents) {
    const vocabulary = new Set();
    
    for (const doc of documents) {
      const tokens = this.preprocessor.preprocess(doc);
      for (const token of tokens) {
        vocabulary.add(token);
      }
    }
    
    return Array.from(vocabulary).sort();
  }

  // Calculate cosine similarity between two vectors
  cosineSimilarity(vec1, vec2) {
    // Dot product
    let dotProduct = 0;
    // Magnitudes
    let magnitude1 = 0;
    let magnitude2 = 0;
    
    for (let i = 0; i < vec1.length; i++) {
      dotProduct += vec1[i] * vec2[i];
      magnitude1 += vec1[i] * vec1[i];
      magnitude2 += vec2[i] * vec2[i];
    }
    
    magnitude1 = Math.sqrt(magnitude1);
    magnitude2 = Math.sqrt(magnitude2);
    
    if (magnitude1 === 0 || magnitude2 === 0) return 0;
    
    return dotProduct / (magnitude1 * magnitude2);
  }

  // Find similar documents
  findSimilarDocuments(query, documents, topK = 5) {
    // Create vocabulary
    const vocabulary = this.createVocabulary([...documents, query]);
    
    // Calculate TF-IDF vectors
    const queryVector = this.tfidfVector(query, vocabulary, documents);
    const docVectors = documents.map(doc => this.tfidfVector(doc, vocabulary, documents));
    
    // Calculate similarities
    const similarities = docVectors.map((vec, index) => ({
      index: index,
      similarity: this.cosineSimilarity(queryVector, vec)
    }));
    
    // Sort by similarity and return top K
    similarities.sort((a, b) => b.similarity - a.similarity);
    return similarities.slice(0, topK);
  }
}

class NgramModel {
  constructor(n = 2) {
    this.n = n;
    this.ngrams = new Map();
    this.vocabulary = new Set();
  }

  // Tokenize and create n-grams
  createNgrams(text) {
    const preprocessor = new TextPreprocessor();
    const tokens = preprocessor.preprocess(text);
    
    // Add tokens to vocabulary
    tokens.forEach(token => this.vocabulary.add(token));
    
    // Create n-grams
    const ngrams = [];
    for (let i = 0; i <= tokens.length - this.n; i++) {
      const ngram = tokens.slice(i, i + this.n);
      ngrams.push(ngram);
    }
    
    return ngrams;
  }

  // Train the model
  train(texts) {
    // Reset model
    this.ngrams.clear();
    this.vocabulary.clear();
    
    // Process all texts
    for (const text of texts) {
      const ngrams = this.createNgrams(text);
      
      // Count n-grams
      for (const ngram of ngrams) {
        const key = ngram.slice(0, -1).join(' '); // Context
        const next = ngram[ngram.length - 1];     // Next word
        
        if (!this.ngrams.has(key)) {
          this.ngrams.set(key, new Map());
        }
        
        const contextMap = this.ngrams.get(key);
        contextMap.set(next, (contextMap.get(next) || 0) + 1);
      }
    }
  }

  // Get probability distribution for next word
  getNextWordProbabilities(context) {
    const preprocessor = new TextPreprocessor();
    const contextTokens = preprocessor.preprocess(context);
    const key = contextTokens.slice(-this.n + 1).join(' ');
    
    if (!this.ngrams.has(key)) {
      // Return uniform distribution over vocabulary
      const uniformProb = 1.0 / this.vocabulary.size;
      const probabilities = {};
      for (const word of this.vocabulary) {
        probabilities[word] = uniformProb;
      }
      return probabilities;
    }
    
    // Calculate probabilities
    const contextMap = this.ngrams.get(key);
    const total = Array.from(contextMap.values()).reduce((sum, count) => sum + count, 0);
    const probabilities = {};
    
    for (const [word, count] of contextMap) {
      probabilities[word] = count / total;
    }
    
    // Add unseen words with small probability
    const unseenProb = 0.01;
    for (const word of this.vocabulary) {
      if (!probabilities[word]) {
        probabilities[word] = unseenProb;
      }
    }
    
    return probabilities;
  }

  // Generate text
  generateText(startText, maxLength = 50) {
    const preprocessor = new TextPreprocessor();
    let tokens = preprocessor.preprocess(startText);
    
    for (let i = 0; i < maxLength; i++) {
      // Get context
      const context = tokens.slice(-this.n + 1).join(' ');
      
      // Get next word probabilities
      const probabilities = this.getNextWordProbabilities(context);
      
      // Sample next word
      const words = Object.keys(probabilities);
      const probs = Object.values(probabilities);
      
      // Simple sampling
      const rand = Math.random();
      let cumulative = 0;
      let nextWord = words[0];
      
      for (let j = 0; j < words.length; j++) {
        cumulative += probs[j];
        if (rand < cumulative) {
          nextWord = words[j];
          break;
        }
      }
      
      tokens.push(nextWord);
    }
    
    return tokens.join(' ');
  }
}

// Generate sample text data
function generateTextData(nSamples = 100) {
  const texts = [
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
  ];
  
  // Expand dataset by adding variations
  const expandedTexts = [];
  for (let i = 0; i < nSamples; i++) {
    const baseText = texts[i % texts.length];
    // Add some noise/variation
    const variation = baseText + " " + (i % 2 === 0 ? "indeed" : "certainly");
    expandedTexts.push(variation);
  }
  
  return expandedTexts;
}

// Demonstration of NLP
function demonstrateNLP() {
  console.log("Natural Language Processing (NLP) Implementation in JavaScript");
  console.log("========================================================");

  // Generate sample data
  console.log("\n1. Generating sample text data...");
  const texts = generateTextData(50);
  console.log(`Generated ${texts.length} text samples`);
  
  // Show sample texts
  console.log("\nSample texts:");
  for (let i = 0; i < 3; i++) {
    console.log(`  ${i+1}. ${texts[i]}`);
  }
  
  // Text preprocessing
  console.log("\n2. Text Preprocessing:");
  const preprocessor = new TextPreprocessor();
  
  const sampleText = "The Quick Brown Fox Jumps Over the Lazy Dog!";
  console.log(`Original text: "${sampleText}"`);
  
  const lowerText = preprocessor.toLowerCase(sampleText);
  console.log(`Lowercase: "${lowerText}"`);
  
  const noPunctText = preprocessor.removePunctuation(lowerText);
  console.log(`No punctuation: "${noPunctText}"`);
  
  const tokens = preprocessor.tokenize(noPunctText);
  console.log(`Tokens: [${tokens.join(', ')}]`);
  
  const noStopWords = preprocessor.removeStopWords(tokens);
  console.log(`No stop words: [${noStopWords.join(', ')}]`);
  
  const stemmed = preprocessor.stemTokens(noStopWords);
  console.log(`Stemmed: [${stemmed.join(', ')}]`);
  
  const fullyProcessed = preprocessor.preprocess(sampleText);
  console.log(`Fully processed: [${fullyProcessed.join(', ')}]`);
  
  // Simple NLP operations
  console.log("\n3. Simple NLP Operations:");
  const nlp = new SimpleNLP();
  
  // TF-IDF example
  const documents = [
    "The cat sat on the mat",
    "The dog ran in the park",
    "Cats and dogs are pets"
  ];
  
  const vocabulary = nlp.createVocabulary(documents);
  console.log(`\nVocabulary: [${vocabulary.join(', ')}]`);
  
  const tfidfVector1 = nlp.tfidfVector(documents[0], vocabulary, documents);
  console.log(`\nTF-IDF vector for "${documents[0]}":`);
  console.log(`  [${tfidfVector1.map(v => v.toFixed(4)).join(', ')}]`);
  
  // Similarity search
  const query = "The cat in the park";
  const similarities = nlp.findSimilarDocuments(query, documents, 3);
  console.log(`\nSimilar documents to "${query}":`);
  similarities.forEach((sim, index) => {
    console.log(`  ${index+1}. "${documents[sim.index]}" (similarity: ${sim.similarity.toFixed(4)})`);
  });
  
  // N-gram model
  console.log("\n4. N-gram Language Model:");
  const ngramModel = new NgramModel(3); // Trigram model
  
  // Train model
  console.log("Training trigram model...");
  ngramModel.train(texts.slice(0, 20));
  console.log(`Vocabulary size: ${ngramModel.vocabulary.size}`);
  console.log(`Number of contexts: ${ngramModel.ngrams.size}`);
  
  // Generate text
  const generatedText = ngramModel.generateText("machine learning", 10);
  console.log(`\nGenerated text: "${generatedText}"`);
  
  // Show next word probabilities
  const nextWordProbs = ngramModel.getNextWordProbabilities("machine");
  console.log(`\nNext word probabilities after "machine":`);
  const sortedProbs = Object.entries(nextWordProbs)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 5);
  sortedProbs.forEach(([word, prob]) => {
    console.log(`  ${word}: ${prob.toFixed(4)}`);
  });
}

// Run demonstrations if this file is executed directly
if (typeof require !== 'undefined' && require.main === module) {
  demonstrateNLP();
}

// Export for use in other modules
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { TextPreprocessor, SimpleNLP, NgramModel, generateTextData };
}