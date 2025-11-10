import { CourseStructure } from "../types/course";

export const courseStructure: CourseStructure = {
  title: "Complete AI/ML Developer: From Mathematics to Production",
  duration: "12 Weeks",
  prerequisites: ["Basic programming knowledge", "High school mathematics"],
  modules: [
    {
      id: "mathematical-foundations",
      title: "MATHEMATICAL FOUNDATIONS",
      duration: "Weeks 1-3",
      color: "blue",
      weeks: [
        {
          week: 1,
          title: "Linear Algebra for AI",
          topics: [
            "Vectors and vector operations",
            "Matrices and matrix operations", 
            "Systems of linear equations",
            "Eigenvalues and eigenvectors",
            "Singular Value Decomposition (SVD)"
          ],
          examples: {
            javascript: ["linear-algebra-js.js - Core vector and matrix operations", "vector-transformations.js - Vector transformation examples", "2d-transformations.js - 2D transformation matrices"],
            python: ["linear-algebra-python.py - NumPy-based linear algebra operations"]
          }
        },
        {
          week: 2,
          title: "Calculus for Machine Learning",
          topics: [
            "Derivatives and partial derivatives",
            "Gradient and gradient descent",
            "Chain rule and backpropagation",
            "Integration basics",
            "Multivariable calculus"
          ],
          examples: {
            javascript: ["gradient-descent-js.js - Gradient descent implementation", "calculus-js.js - Derivative calculations"],
            python: ["gradient-descent-python.py - Gradient descent with automatic differentiation", "calculus-python.py - Calculus operations with PyTorch"]
          }
        },
        {
          week: 3,
          title: "Probability and Statistics",
          topics: [
            "Probability distributions",
            "Bayes' theorem",
            "Statistical inference",
            "Hypothesis testing",
            "Maximum likelihood estimation"
          ],
          examples: {
            javascript: ["probability-js.js - Probability distributions and simulations", "statistics-js.js - Statistical inference"],
            python: ["probability-python.py - Scipy.stats for probability distributions", "statistics-python.py - Statistical analysis with Python"]
          }
        }
      ]
    },
    {
      id: "ml-fundamentals",
      title: "MACHINE LEARNING FUNDAMENTALS",
      duration: "Weeks 4-6",
      color: "emerald",
      weeks: [
        {
          week: 4,
          title: "Linear and Logistic Regression",
          topics: [
            "Linear regression model",
            "Cost functions and optimization",
            "Logistic regression for classification",
            "Regularization techniques",
            "Model evaluation metrics"
          ],
          examples: {
            javascript: ["linear-regression-js.js - Linear regression from scratch", "logistic-regression-js.js - Logistic regression implementation"],
            python: ["linear-regression-python.py - Scikit-learn linear regression", "logistic-regression-python.py - Logistic regression with sklearn"]
          }
        },
        {
          week: 5,
          title: "Decision Trees and Ensemble Methods",
          topics: [
            "Decision tree algorithms",
            "Random forests",
            "Boosting techniques",
            "Feature importance",
            "Overfitting and pruning"
          ],
          examples: {
            javascript: ["decision-tree-js.js - Decision tree implementation", "knn-js.js - K-Nearest Neighbors classifier"],
            python: ["decision-tree-python.py - Advanced sklearn decision trees", "knn-python.py - Support Vector Machines with sklearn"]
          }
        },
        {
          week: 6,
          title: "Unsupervised Learning",
          topics: [
            "Clustering algorithms (K-Means, Hierarchical)",
            "Dimensionality reduction (PCA, t-SNE)",
            "Anomaly detection",
            "Association rules",
            "Density estimation"
          ],
          examples: {
            javascript: ["kmeans-js.js - K-means clustering implementation", "pca-js.js - Principal Component Analysis"],
            python: ["kmeans-python.py - Clustering with sklearn", "pca-python.py - Dimensionality reduction with sklearn"]
          }
        }
      ]
    },
    {
      id: "deep-learning",
      title: "DEEP LEARNING",
      duration: "Weeks 7-9",
      color: "violet",
      weeks: [
        {
          week: 7,
          title: "Neural Networks Fundamentals",
          topics: [
            "Perceptrons and activation functions",
            "Forward and backward propagation",
            "Loss functions",
            "Optimization algorithms",
            "Regularization in neural networks"
          ],
          examples: {
            javascript: ["neural-network-js.js - Neural network from scratch", "backpropagation-js.js - Backpropagation implementation"],
            python: ["neural-network-python.py - TensorFlow/Keras neural networks", "backpropagation-python.py - PyTorch fundamentals"]
          }
        },
        {
          week: 8,
          title: "Convolutional Neural Networks",
          topics: [
            "CNN architecture",
            "Convolution and pooling operations",
            "Transfer learning",
            "Image classification",
            "Object detection basics"
          ],
          examples: {
            javascript: ["cnn-js.js - Convolutional Neural Network"],
            python: ["cnn-python.py - CNN with TensorFlow/Keras"]
          }
        },
        {
          week: 9,
          title: "Recurrent Neural Networks",
          topics: [
            "RNN architecture",
            "LSTM and GRU cells",
            "Sequence modeling",
            "Natural Language Processing basics",
            "Attention mechanisms"
          ],
          examples: {
            javascript: ["rnn-js.js - Recurrent Neural Network", "cnn-js.js - Additional CNN examples"],
            python: ["rnn-python.py - LSTM for time series", "cnn-python.py - Transfer learning with ResNet"]
          }
        }
      ]
    },
    {
      id: "production",
      title: "PRODUCTION AND DEPLOYMENT",
      duration: "Weeks 10-12",
      color: "amber",
      weeks: [
        {
          week: 10,
          title: "Natural Language Processing",
          topics: [
            "Text preprocessing",
            "Word embeddings",
            "Sentiment analysis",
            "Named entity recognition",
            "Transformer models"
          ],
          examples: {
            javascript: ["nlp-js.js - NLP with TensorFlow.js", "sentiment-js.js - Sentiment analysis app"],
            python: ["nlp-python.py - SpaCy for NLP", "sentiment-python.py - Transformer models for text"]
          }
        },
        {
          week: 11,
          title: "Computer Vision Applications",
          topics: [
            "Advanced CNN architectures",
            "Object detection and segmentation",
            "Generative models (GANs)",
            "Image captioning",
            "Video analysis"
          ],
          examples: {
            javascript: ["computer-vision-js.js - Computer vision in browser", "object-detection-js.js - Real-time object detection"],
            python: ["computer-vision-python.py - OpenCV integration", "object-detection-python.py - YOLO/Object detection"]
          }
        },
        {
          week: 12,
          title: "Model Deployment and MLOps",
          topics: [
            "Model serialization",
            "API development with Flask/FastAPI",
            "Containerization with Docker",
            "Cloud deployment",
            "Monitoring and maintenance"
          ],
          examples: {
            javascript: ["model-serving-js.js - Node.js ML API"],
            python: ["model-serving-python.py - Flask API for model serving", "deployment-python.py - Cloud deployment", "mlops-python.py - CI/CD for ML"]
          }
        }
      ]
    }
  ],
  capstoneProjects: [
    {
      id: "project-1",
      title: "Linear Algebra Library",
      description: "Build a comprehensive linear algebra library from scratch with vector and matrix operations",
      week: 3,
      technologies: ["JavaScript", "Python", "Mathematics"],
      status: "not_started"
    },
    {
      id: "project-2",
      title: "ML Pipeline Project",
      description: "End-to-end machine learning pipeline with data preprocessing, model training, and evaluation",
      week: 6,
      technologies: ["JavaScript", "Python", "Scikit-learn", "Pandas"],
      status: "not_started"
    },
    {
      id: "project-3",
      title: "Deep Learning Project",
      description: "Implementation of neural networks from scratch and using popular frameworks",
      week: 9,
      technologies: ["JavaScript", "Python", "TensorFlow", "PyTorch"],
      status: "not_started"
    },
    {
      id: "project-4",
      title: "Production Project",
      description: "Deployed ML application with web interface",
      week: 12,
      technologies: ["JavaScript", "Python", "Flask", "Node.js", "Docker"],
      status: "not_started"
    }
  ]
};
