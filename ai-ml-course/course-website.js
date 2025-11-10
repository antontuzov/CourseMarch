// Course Website - JavaScript Implementations Showcase
// This file demonstrates how to use the JavaScript implementations from the AI/ML course

// Import all the JavaScript implementations from the course
// Note: In a real implementation, these would be properly imported as modules

// For demonstration purposes, we'll create a simple web server to serve our course content
const http = require('http');
const fs = require('fs');
const path = require('path');

// Serve static files
function serveStaticFile(res, filePath) {
    fs.readFile(filePath, (err, data) => {
        if (err) {
            res.writeHead(404);
            res.end('File not found');
            return;
        }
        
        // Set content type based on file extension
        const ext = path.extname(filePath);
        let contentType = 'text/html';
        
        if (ext === '.css') contentType = 'text/css';
        else if (ext === '.js') contentType = 'text/javascript';
        else if (ext === '.json') contentType = 'application/json';
        else if (ext === '.png') contentType = 'image/png';
        else if (ext === '.jpg') contentType = 'image/jpg';
        
        res.writeHead(200, { 'Content-Type': contentType });
        res.end(data);
    });
}

// Create HTTP server
const server = http.createServer((req, res) => {
    console.log(`Request: ${req.method} ${req.url}`);
    
    // Handle CORS
    res.setHeader('Access-Control-Allow-Origin', '*');
    res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
    res.setHeader('Access-Control-Allow-Headers', 'Content-Type');
    
    if (req.method === 'OPTIONS') {
        res.writeHead(200);
        res.end();
        return;
    }
    
    // Route requests
    if (req.url === '/' || req.url === '/index.html') {
        serveStaticFile(res, path.join(__dirname, 'index.html'));
    } else if (req.url === '/style.css') {
        serveStaticFile(res, path.join(__dirname, 'style.css'));
    } else if (req.url.startsWith('/api/')) {
        handleApiRequest(req, res);
    } else if (req.url.endsWith('.js')) {
        serveStaticFile(res, path.join(__dirname, req.url));
    } else {
        // Default to index.html for SPA routing
        serveStaticFile(res, path.join(__dirname, 'index.html'));
    }
});

// Handle API requests for demonstrations
function handleApiRequest(req, res) {
    const urlParts = req.url.split('/');
    const apiEndpoint = urlParts[2];
    
    if (apiEndpoint === 'vector') {
        handleVectorApi(req, res);
    } else if (apiEndpoint === 'matrix') {
        handleMatrixApi(req, res);
    } else {
        res.writeHead(404);
        res.end(JSON.stringify({ error: 'API endpoint not found' }));
    }
}

// Handle vector operations API
function handleVectorApi(req, res) {
    let body = '';
    req.on('data', chunk => {
        body += chunk.toString();
    });
    
    req.on('end', () => {
        try {
            const data = JSON.parse(body);
            const { operation, vector1, vector2 } = data;
            
            // For demonstration, we'll implement vector operations here
            class Vector {
                constructor(elements) {
                    this.elements = elements.map(Number);
                }
                
                add(vector) {
                    if (this.elements.length !== vector.elements.length) {
                        throw new Error("Vectors must have the same dimensions for addition");
                    }
                    const result = this.elements.map((val, i) => val + vector.elements[i]);
                    return new Vector(result);
                }
                
                subtract(vector) {
                    if (this.elements.length !== vector.elements.length) {
                        throw new Error("Vectors must have the same dimensions for subtraction");
                    }
                    const result = this.elements.map((val, i) => val - vector.elements[i]);
                    return new Vector(result);
                }
                
                dot(vector) {
                    if (this.elements.length !== vector.elements.length) {
                        throw new Error("Vectors must have the same dimensions for dot product");
                    }
                    return this.elements.reduce((sum, val, i) => sum + val * vector.elements[i], 0);
                }
                
                magnitude() {
                    return Math.sqrt(this.elements.reduce((sum, val) => sum + val * val, 0));
                }
                
                normalize() {
                    const mag = this.magnitude();
                    if (mag === 0) {
                        throw new Error("Cannot normalize zero vector");
                    }
                    return new Vector(this.elements.map(val => val / mag));
                }
            }
            
            const v1 = new Vector(vector1);
            let result;
            
            switch(operation) {
                case 'add':
                    const v2 = new Vector(vector2);
                    result = v1.add(v2);
                    break;
                case 'subtract':
                    const v3 = new Vector(vector2);
                    result = v1.subtract(v3);
                    break;
                case 'dot':
                    const v4 = new Vector(vector2);
                    result = { value: v1.dot(v4) };
                    break;
                case 'magnitude':
                    result = { value: v1.magnitude() };
                    break;
                case 'normalize':
                    result = v1.normalize();
                    break;
                default:
                    throw new Error('Unknown operation');
            }
            
            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({
                success: true,
                result: result.elements || result
            }));
        } catch (error) {
            res.writeHead(400, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({
                success: false,
                error: error.message
            }));
        }
    });
}

// Handle matrix operations API
function handleMatrixApi(req, res) {
    let body = '';
    req.on('data', chunk => {
        body += chunk.toString();
    });
    
    req.on('end', () => {
        try {
            const data = JSON.parse(body);
            const { operation, matrix1, matrix2 } = data;
            
            // For demonstration, we'll implement matrix operations here
            class Matrix {
                constructor(rows) {
                    this.rows = rows.map(row => row.map(Number));
                    this.rowsCount = rows.length;
                    this.colsCount = rows[0] ? rows[0].length : 0;
                }
                
                add(matrix) {
                    if (this.rowsCount !== matrix.rowsCount || this.colsCount !== matrix.colsCount) {
                        throw new Error("Matrices must have the same dimensions for addition");
                    }
                    
                    const result = [];
                    for (let i = 0; i < this.rowsCount; i++) {
                        const row = [];
                        for (let j = 0; j < this.colsCount; j++) {
                            row.push(this.rows[i][j] + matrix.rows[i][j]);
                        }
                        result.push(row);
                    }
                    
                    return new Matrix(result);
                }
                
                multiply(matrix) {
                    if (this.colsCount !== matrix.rowsCount) {
                        throw new Error("Number of columns in first matrix must equal number of rows in second matrix");
                    }
                    
                    const result = [];
                    for (let i = 0; i < this.rowsCount; i++) {
                        const row = [];
                        for (let j = 0; j < matrix.colsCount; j++) {
                            let sum = 0;
                            for (let k = 0; k < this.colsCount; k++) {
                                sum += this.rows[i][k] * matrix.rows[k][j];
                            }
                            row.push(sum);
                        }
                        result.push(row);
                    }
                    
                    return new Matrix(result);
                }
                
                transpose() {
                    const result = [];
                    for (let j = 0; j < this.colsCount; j++) {
                        const row = [];
                        for (let i = 0; i < this.rowsCount; i++) {
                            row.push(this.rows[i][j]);
                        }
                        result.push(row);
                    }
                    
                    return new Matrix(result);
                }
            }
            
            const m1 = new Matrix(matrix1);
            let result;
            
            switch(operation) {
                case 'add':
                    const m2 = new Matrix(matrix2);
                    result = m1.add(m2);
                    break;
                case 'multiply':
                    const m3 = new Matrix(matrix2);
                    result = m1.multiply(m3);
                    break;
                case 'transpose':
                    result = m1.transpose();
                    break;
                default:
                    throw new Error('Unknown operation');
            }
            
            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({
                success: true,
                result: result.rows
            }));
        } catch (error) {
            res.writeHead(400, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({
                success: false,
                error: error.message
            }));
        }
    });
}

// Start the server
const PORT = process.env.PORT || 3001;
server.listen(PORT, () => {
    console.log(`AI/ML Course Website running at http://localhost:${PORT}/`);
    console.log('Press Ctrl+C to stop the server');
});

// Handle graceful shutdown
process.on('SIGINT', () => {
    console.log('\nShutting down server...');
    server.close(() => {
        console.log('Server stopped');
        process.exit(0);
    });
});