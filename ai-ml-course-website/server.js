import express from 'express';
import cors from 'cors';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = process.env.PORT || 3001;

// Middleware
app.use(cors());
app.use(express.json());

// Serve static files from the React app build directory
app.use(express.static(path.join(__dirname, 'dist')));

// API routes
app.get('/api/course', (req, res) => {
  res.json({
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
              javascript: ["Matrix operations library", "Vector transformations", "2D/3D transformations"],
              python: ["NumPy for linear algebra", "Solving linear systems", "Principal Component Analysis (PCA)"]
            }
          }
        ]
      }
    ]
  });
});

app.post('/api/execute-python', (req, res) => {
  const { code } = req.body;
  // In a real implementation, this would execute Python code
  // For now, we'll just return a mock response
  res.json({
    result: `Python code executed successfully:\n${code.substring(0, 100)}${code.length > 100 ? '...' : ''}`,
    executionTime: Math.random() * 1000
  });
});

// Simple fallback route
app.get('/health', (req, res) => {
  res.json({ status: 'OK', timestamp: new Date().toISOString() });
});

app.listen(PORT, () => {
  console.log(`Server is running on port ${PORT}`);
});