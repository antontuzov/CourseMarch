// Test JavaScript implementations from the AI/ML course

// Test Linear Algebra implementations
const { Vector, Matrix } = require('./module1/week1/linear-algebra-js.js');

console.log("Testing Linear Algebra Implementations");
console.log("====================================");

// Test Vector operations
console.log("\n1. Testing Vector Operations:");
const v1 = new Vector([1, 2, 3]);
const v2 = new Vector([4, 5, 6]);

console.log(`v1 = ${v1.toString()}`);
console.log(`v2 = ${v2.toString()}`);
console.log(`v1 + v2 = ${v1.add(v2).toString()}`);
console.log(`v1 - v2 = ${v1.subtract(v2).toString()}`);
console.log(`v1 * 2 = ${v1.multiply(2).toString()}`);
console.log(`v1 · v2 = ${v1.dot(v2)}`);
console.log(`|v1| = ${v1.magnitude()}`);
console.log(`normalize(v1) = ${v1.normalize().toString()}`);

// Test Matrix operations
console.log("\n2. Testing Matrix Operations:");
const m1 = new Matrix([
  [1, 2, 3],
  [4, 5, 6]
]);

const m2 = new Matrix([
  [7, 8],
  [9, 10],
  [11, 12]
]);

console.log("m1 =");
console.log(m1.toString());
console.log("m2 =");
console.log(m2.toString());
console.log("m1 * m2 =");
console.log(m1.multiplyMatrix(m2).toString());

// Test Model Serving implementation
console.log("\n3. Testing Model Serving Implementation:");
const { SimpleLinearRegression, SimpleClassifier } = require('./module4/week12/model-serving-js.js');

const regressionModel = new SimpleLinearRegression();
console.log(`Regression prediction for [1.0, 1.0]: ${regressionModel.predict([1.0, 1.0])}`);

const classificationModel = new SimpleClassifier();
console.log(`Classification prediction for [2.0, 2.0]: ${classificationModel.predict([2.0, 2.0])}`);

console.log("\nAll tests completed successfully!");