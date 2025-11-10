// Test API endpoints for the course website

async function testVectorApi() {
    try {
        // Test vector addition
        const response = await fetch('http://localhost:3001/api/vector', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                operation: 'add',
                vector1: [1, 2, 3],
                vector2: [4, 5, 6]
            })
        });
        
        const result = await response.json();
        console.log('Vector Addition Test:', result);
        
        // Test dot product
        const dotResponse = await fetch('http://localhost:3001/api/vector', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                operation: 'dot',
                vector1: [1, 2, 3],
                vector2: [4, 5, 6]
            })
        });
        
        const dotResult = await dotResponse.json();
        console.log('Dot Product Test:', dotResult);
        
    } catch (error) {
        console.error('Error testing vector API:', error);
    }
}

async function testMatrixApi() {
    try {
        // Test matrix multiplication
        const response = await fetch('http://localhost:3001/api/matrix', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                operation: 'multiply',
                matrix1: [[1, 2], [3, 4]],
                matrix2: [[5, 6], [7, 8]]
            })
        });
        
        const result = await response.json();
        console.log('Matrix Multiplication Test:', result);
        
    } catch (error) {
        console.error('Error testing matrix API:', error);
    }
}

// Run tests
console.log('Testing Course Website API Endpoints...');
testVectorApi();
testMatrixApi();