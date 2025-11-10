// Object Detection Implementation in JavaScript
// Week 11: Computer Vision

class BoundingBox {
  constructor(x, y, width, height, confidence = 1.0, label = "object") {
    this.x = x;           // Top-left x coordinate
    this.y = y;           // Top-left y coordinate
    this.width = width;   // Width of bounding box
    this.height = height; // Height of bounding box
    this.confidence = confidence; // Confidence score
    this.label = label;   // Object label
  }

  // Calculate area of bounding box
  area() {
    return this.width * this.height;
  }

  // Calculate intersection over union (IoU) with another bounding box
  iou(other) {
    // Calculate intersection coordinates
    const x1 = Math.max(this.x, other.x);
    const y1 = Math.max(this.y, other.y);
    const x2 = Math.min(this.x + this.width, other.x + other.width);
    const y2 = Math.min(this.y + this.height, other.y + other.height);
    
    // Calculate intersection area
    const intersectionArea = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    
    // Calculate union area
    const unionArea = this.area() + other.area() - intersectionArea;
    
    // Return IoU
    return unionArea > 0 ? intersectionArea / unionArea : 0;
  }

  // Check if this bounding box contains another
  contains(other) {
    return (
      this.x <= other.x &&
      this.y <= other.y &&
      this.x + this.width >= other.x + other.width &&
      this.y + this.height >= other.y + other.height
    );
  }

  // Check if this bounding box overlaps with another
  overlaps(other) {
    return (
      this.x < other.x + other.width &&
      this.x + this.width > other.x &&
      this.y < other.y + other.height &&
      this.y + this.height > other.y
    );
  }
}

class SimpleObjectDetector {
  constructor() {
    // Simple color-based object templates
    this.objectTemplates = {
      'red_object': { r: 255, g: 0, b: 0, threshold: 50 },
      'green_object': { r: 0, g: 255, b: 0, threshold: 50 },
      'blue_object': { r: 0, g: 0, b: 255, threshold: 50 },
      'yellow_object': { r: 255, g: 255, b: 0, threshold: 50 }
    };
  }

  // Detect objects by color matching
  detectByColor(image) {
    const height = image.length;
    const width = image[0].length;
    const detections = [];
    
    // For each object template
    for (const [label, template] of Object.entries(this.objectTemplates)) {
      // Scan image for matching pixels
      const matches = [];
      
      for (let i = 0; i < height; i++) {
        for (let j = 0; j < width; j++) {
          const pixel = image[i][j];
          const r = pixel[0];
          const g = pixel[1];
          const b = pixel[2];
          
          // Calculate color distance
          const distance = Math.sqrt(
            Math.pow(r - template.r, 2) +
            Math.pow(g - template.g, 2) +
            Math.pow(b - template.b, 2)
          );
          
          // If within threshold, consider it a match
          if (distance <= template.threshold) {
            matches.push({ x: j, y: i });
          }
        }
      }
      
      // If we found matches, create bounding boxes
      if (matches.length > 0) {
        // Simple clustering: group nearby matches
        const clusters = this.clusterMatches(matches, 10);
        
        // Create bounding boxes for each cluster
        for (const cluster of clusters) {
          if (cluster.length > 5) { // Minimum cluster size
            const bbox = this.createBoundingBox(cluster, label, 0.8);
            detections.push(bbox);
          }
        }
      }
    }
    
    return detections;
  }

  // Cluster nearby matches
  clusterMatches(matches, maxDistance) {
    const clusters = [];
    const visited = new Array(matches.length).fill(false);
    
    for (let i = 0; i < matches.length; i++) {
      if (visited[i]) continue;
      
      const cluster = [matches[i]];
      visited[i] = true;
      
      // Find nearby matches
      for (let j = i + 1; j < matches.length; j++) {
        if (visited[j]) continue;
        
        const distance = Math.sqrt(
          Math.pow(matches[i].x - matches[j].x, 2) +
          Math.pow(matches[i].y - matches[j].y, 2)
        );
        
        if (distance <= maxDistance) {
          cluster.push(matches[j]);
          visited[j] = true;
        }
      }
      
      clusters.push(cluster);
    }
    
    return clusters;
  }

  // Create bounding box from cluster of points
  createBoundingBox(cluster, label, confidence) {
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    
    for (const point of cluster) {
      minX = Math.min(minX, point.x);
      minY = Math.min(minY, point.y);
      maxX = Math.max(maxX, point.x);
      maxY = Math.max(maxY, point.y);
    }
    
    // Add some padding
    const padding = 2;
    minX = Math.max(0, minX - padding);
    minY = Math.max(0, minY - padding);
    maxX = Math.min(1000, maxX + padding); // Assuming max width of 1000
    maxY = Math.min(1000, maxY + padding); // Assuming max height of 1000
    
    return new BoundingBox(
      minX, minY,
      maxX - minX, maxY - minY,
      confidence,
      label
    );
  }

  // Non-Maximum Suppression to remove duplicate detections
  nonMaxSuppression(boxes, iouThreshold = 0.5) {
    // Sort boxes by confidence (descending)
    boxes.sort((a, b) => b.confidence - a.confidence);
    
    const keep = [];
    const suppress = new Array(boxes.length).fill(false);
    
    for (let i = 0; i < boxes.length; i++) {
      if (suppress[i]) continue;
      
      keep.push(boxes[i]);
      
      // Suppress overlapping boxes
      for (let j = i + 1; j < boxes.length; j++) {
        if (suppress[j]) continue;
        
        const iou = boxes[i].iou(boxes[j]);
        if (iou > iouThreshold) {
          suppress[j] = true;
        }
      }
    }
    
    return keep;
  }
}

class SlidingWindowDetector {
  constructor(windowSize = 32, stride = 8) {
    this.windowSize = windowSize;
    this.stride = stride;
  }

  // Sliding window object detection
  detect(image, classifier) {
    const height = image.length;
    const width = image[0].length;
    const detections = [];
    
    // Slide window across image
    for (let y = 0; y <= height - this.windowSize; y += this.stride) {
      for (let x = 0; x <= width - this.windowSize; x += this.stride) {
        // Extract window
        const window = this.extractWindow(image, x, y, this.windowSize);
        
        // Classify window
        const result = classifier.classify(window);
        
        // If confidence is high enough, create detection
        if (result.confidence > 0.7) {
          const bbox = new BoundingBox(
            x, y, this.windowSize, this.windowSize,
            result.confidence,
            result.label
          );
          detections.push(bbox);
        }
      }
    }
    
    return detections;
  }

  // Extract window from image
  extractWindow(image, x, y, size) {
    const window = [];
    
    for (let i = 0; i < size; i++) {
      const row = [];
      for (let j = 0; j < size; j++) {
        // Handle boundaries
        const imgY = Math.min(y + i, image.length - 1);
        const imgX = Math.min(x + j, image[0].length - 1);
        row.push(image[imgY][imgX]);
      }
      window.push(row);
    }
    
    return window;
  }
}

class SimpleClassifier {
  constructor() {
    // Simple templates for classification
    this.templates = {
      'face': [
        [0, 0, 1, 1, 1, 1, 1, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 1, 0],
        [1, 0, 2, 0, 0, 0, 2, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 0, 1],
        [1, 0, 2, 0, 0, 0, 2, 0, 1],
        [1, 0, 0, 2, 2, 2, 0, 0, 1],
        [0, 1, 0, 0, 0, 0, 0, 1, 0],
        [0, 0, 1, 1, 1, 1, 1, 0, 0]
      ],
      'car': [
        [0, 0, 0, 1, 1, 1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1, 1, 1, 1, 0, 0],
        [0, 1, 1, 1, 1, 1, 1, 1, 1, 0],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 2, 1, 1, 2, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [0, 1, 1, 1, 1, 1, 1, 1, 1, 0],
        [0, 0, 1, 1, 1, 1, 1, 1, 0, 0]
      ]
    };
  }

  // Simple template matching classifier
  classify(image) {
    let bestMatch = { label: 'unknown', confidence: 0 };
    
    // Try each template
    for (const [label, template] of Object.entries(this.templates)) {
      const confidence = this.templateMatch(image, template);
      if (confidence > bestMatch.confidence) {
        bestMatch = { label, confidence };
      }
    }
    
    return bestMatch;
  }

  // Template matching
  templateMatch(image, template) {
    const imageHeight = image.length;
    const imageWidth = image[0].length;
    const templateHeight = template.length;
    const templateWidth = template[0].length;
    
    // Resize image to match template if needed
    if (imageHeight !== templateHeight || imageWidth !== templateWidth) {
      // Simple resizing by taking average values
      return 0; // For simplicity, return 0 if sizes don't match
    }
    
    // Calculate similarity
    let matches = 0;
    let total = 0;
    
    for (let i = 0; i < templateHeight; i++) {
      for (let j = 0; j < templateWidth; j++) {
        const imageVal = this.getPixelValue(image[i][j]);
        const templateVal = template[i][j];
        
        if (templateVal !== 0) { // 0 means "don't care"
          total++;
          if (imageVal === templateVal) {
            matches++;
          }
        }
      }
    }
    
    return total > 0 ? matches / total : 0;
  }

  // Get pixel value (simplified)
  getPixelValue(pixel) {
    // For RGB pixels, return average value
    if (Array.isArray(pixel)) {
      return Math.round((pixel[0] + pixel[1] + pixel[2]) / 3 / 85); // 0, 1, 2, or 3
    }
    return pixel;
  }
}

// Generate sample image with objects
function generateSampleImageWithObjects() {
  // Create a 20x20 image with some objects
  const image = [];
  
  for (let i = 0; i < 20; i++) {
    const row = [];
    for (let j = 0; j < 20; j++) {
      // Background (dark gray)
      row.push([50, 50, 50]);
    }
    image.push(row);
  }
  
  // Add a red object (square) at position (2, 2)
  for (let i = 2; i < 6; i++) {
    for (let j = 2; j < 6; j++) {
      image[i][j] = [255, 0, 0]; // Red
    }
  }
  
  // Add a blue object (circle) at position (10, 10)
  const centerX = 12;
  const centerY = 12;
  const radius = 3;
  
  for (let i = 8; i < 16; i++) {
    for (let j = 8; j < 16; j++) {
      const distance = Math.sqrt(Math.pow(i - centerY, 2) + Math.pow(j - centerX, 2));
      if (distance <= radius) {
        image[i][j] = [0, 0, 255]; // Blue
      }
    }
  }
  
  return image;
}

// Demonstration of object detection
function demonstrateObjectDetection() {
  console.log("Object Detection Implementation in JavaScript");
  console.log("=====================================");

  // Generate sample image
  console.log("\n1. Generating sample image with objects...");
  const sampleImage = generateSampleImageWithObjects();
  console.log(`Generated ${sampleImage.length}x${sampleImage[0].length} image with objects`);
  
  // Show sample of image
  console.log("Sample of image (first 8x8 region):");
  for (let i = 0; i < 8; i++) {
    let row = "";
    for (let j = 0; j < 8; j++) {
      const pixel = sampleImage[i][j];
      if (pixel[0] === 255 && pixel[1] === 0 && pixel[2] === 0) {
        row += "██"; // Red
      } else if (pixel[0] === 0 && pixel[1] === 0 && pixel[2] === 255) {
        row += "░░"; // Blue
      } else {
        row += ".."; // Background
      }
    }
    console.log(row);
  }
  
  // Color-based detection
  console.log("\n2. Color-Based Object Detection:");
  const colorDetector = new SimpleObjectDetector();
  const colorDetections = colorDetector.detectByColor(sampleImage);
  console.log(`Found ${colorDetections.length} objects by color:`);
  
  colorDetections.forEach((detection, index) => {
    console.log(`  ${index + 1}. ${detection.label} at (${detection.x}, ${detection.y}) `
              + `size ${detection.width}x${detection.height}, confidence: ${detection.confidence.toFixed(2)}`);
  });
  
  // Apply Non-Maximum Suppression
  console.log("\n3. Applying Non-Maximum Suppression:");
  const filteredDetections = colorDetector.nonMaxSuppression(colorDetections, 0.3);
  console.log(`After NMS: ${filteredDetections.length} objects`);
  
  filteredDetections.forEach((detection, index) => {
    console.log(`  ${index + 1}. ${detection.label} at (${detection.x}, ${detection.y}) `
              + `size ${detection.width}x${detection.height}, confidence: ${detection.confidence.toFixed(2)}`);
  });
  
  // Bounding box operations
  console.log("\n4. Bounding Box Operations:");
  if (filteredDetections.length >= 2) {
    const box1 = filteredDetections[0];
    const box2 = filteredDetections[1];
    
    console.log(`Box 1: (${box1.x}, ${box1.y}) ${box1.width}x${box1.height}`);
    console.log(`Box 2: (${box2.x}, ${box2.y}) ${box2.width}x${box2.height}`);
    
    const iou = box1.iou(box2);
    console.log(`IoU between boxes: ${iou.toFixed(4)}`);
    
    const overlap = box1.overlaps(box2);
    console.log(`Boxes overlap: ${overlap}`);
  }
  
  // Sliding window detection
  console.log("\n5. Sliding Window Detection:");
  const slidingWindowDetector = new SlidingWindowDetector(8, 4);
  const simpleClassifier = new SimpleClassifier();
  
  // Create a simple test image
  const testImage = [];
  for (let i = 0; i < 16; i++) {
    const row = [];
    for (let j = 0; j < 16; j++) {
      // Create a simple face-like pattern
      if ((i >= 4 && i <= 11) && (j >= 4 && j <= 11)) {
        if ((i === 6 && (j === 6 || j === 9)) || // Eyes
            (i === 9 && j >= 6 && j <= 9)) {    // Mouth
          row.push([0, 0, 0]); // Black features
        } else {
          row.push([255, 255, 255]); // White face
        }
      } else {
        row.push([100, 100, 100]); // Gray background
      }
    }
    testImage.push(row);
  }
  
  const slidingDetections = slidingWindowDetector.detect(testImage, simpleClassifier);
  console.log(`Sliding window found ${slidingDetections.length} detections`);
  
  slidingDetections.forEach((detection, index) => {
    console.log(`  ${index + 1}. ${detection.label} at (${detection.x}, ${detection.y}) `
              + `confidence: ${detection.confidence.toFixed(2)}`);
  });
  
  // Template matching example
  console.log("\n6. Template Matching:");
  const faceTemplate = [
    [0, 0, 1, 1, 1, 1, 1, 0, 0],
    [0, 1, 0, 0, 0, 0, 0, 1, 0],
    [1, 0, 2, 0, 0, 0, 2, 0, 1],
    [1, 0, 0, 0, 0, 0, 0, 0, 1],
    [1, 0, 2, 0, 0, 0, 2, 0, 1],
    [1, 0, 0, 2, 2, 2, 0, 0, 1],
    [0, 1, 0, 0, 0, 0, 0, 1, 0],
    [0, 0, 1, 1, 1, 1, 1, 0, 0]
  ];
  
  console.log("Face template:");
  faceTemplate.forEach(row => {
    console.log("  " + row.map(val => val === 0 ? "." : val === 1 ? "O" : "X").join(" "));
  });
  
  // Performance metrics
  console.log("\n7. Performance Metrics:");
  const groundTruth = [
    new BoundingBox(2, 2, 4, 4, 1.0, "red_object"),
    new BoundingBox(9, 9, 6, 6, 1.0, "blue_object")
  ];
  
  const predictions = filteredDetections;
  
  if (predictions.length > 0 && groundTruth.length > 0) {
    // Simple accuracy calculation
    let correct = 0;
    for (const pred of predictions) {
      for (const truth of groundTruth) {
        if (pred.iou(truth) > 0.5) { // IoU threshold
          correct++;
          break;
        }
      }
    }
    
    const precision = predictions.length > 0 ? correct / predictions.length : 0;
    const recall = groundTruth.length > 0 ? correct / groundTruth.length : 0;
    const f1 = (precision + recall) > 0 ? 2 * (precision * recall) / (precision + recall) : 0;
    
    console.log(`Precision: ${precision.toFixed(4)}`);
    console.log(`Recall: ${recall.toFixed(4)}`);
    console.log(`F1-Score: ${f1.toFixed(4)}`);
  }
}

// Run demonstrations if this file is executed directly
if (typeof require !== 'undefined' && require.main === module) {
  demonstrateObjectDetection();
}

// Export for use in other modules
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { 
    BoundingBox, 
    SimpleObjectDetector, 
    SlidingWindowDetector, 
    SimpleClassifier, 
    generateSampleImageWithObjects 
  };
}