// Computer Vision Basics Implementation in JavaScript
// Week 11: Computer Vision

class ImageProcessor {
  constructor() {
    // Kernel for edge detection (Sobel operator)
    this.sobelX = [
      [-1, 0, 1],
      [-2, 0, 2],
      [-1, 0, 1]
    ];
    
    this.sobelY = [
      [-1, -2, -1],
      [ 0,  0,  0],
      [ 1,  2,  1]
    ];
    
    // Kernel for Gaussian blur
    this.gaussianBlur = [
      [1/16, 2/16, 1/16],
      [2/16, 4/16, 2/16],
      [1/16, 2/16, 1/16]
    ];
  }

  // Convert RGB to grayscale
  rgbToGrayscale(image) {
    const grayscale = [];
    const height = image.length;
    const width = image[0].length;
    
    for (let i = 0; i < height; i++) {
      const row = [];
      for (let j = 0; j < width; j++) {
        const pixel = image[i][j];
        // Weighted average for grayscale conversion
        const gray = 0.299 * pixel[0] + 0.587 * pixel[1] + 0.114 * pixel[2];
        row.push(Math.round(gray));
      }
      grayscale.push(row);
    }
    
    return grayscale;
  }

  // Apply convolution with a kernel
  convolve(image, kernel) {
    const height = image.length;
    const width = image[0].length;
    const kernelSize = kernel.length;
    const halfKernel = Math.floor(kernelSize / 2);
    
    const result = [];
    
    for (let i = 0; i < height; i++) {
      const row = [];
      for (let j = 0; j < width; j++) {
        let sum = 0;
        
        // Apply kernel
        for (let ki = 0; ki < kernelSize; ki++) {
          for (let kj = 0; kj < kernelSize; kj++) {
            const imageI = i + ki - halfKernel;
            const imageJ = j + kj - halfKernel;
            
            // Handle boundaries (zero padding)
            if (imageI >= 0 && imageI < height && imageJ >= 0 && imageJ < width) {
              sum += image[imageI][imageJ] * kernel[ki][kj];
            }
          }
        }
        
        row.push(Math.round(sum));
      }
      result.push(row);
    }
    
    return result;
  }

  // Apply Gaussian blur
  gaussianBlur(image) {
    return this.convolve(image, this.gaussianBlur);
  }

  // Detect edges using Sobel operator
  detectEdges(image) {
    // Apply Sobel operators
    const gradX = this.convolve(image, this.sobelX);
    const gradY = this.convolve(image, this.sobelY);
    
    // Calculate gradient magnitude
    const edges = [];
    const height = image.length;
    const width = image[0].length;
    
    for (let i = 0; i < height; i++) {
      const row = [];
      for (let j = 0; j < width; j++) {
        const magnitude = Math.sqrt(
          gradX[i][j] * gradX[i][j] + gradY[i][j] * gradY[i][j]
        );
        row.push(Math.round(magnitude));
      }
      edges.push(row);
    }
    
    return edges;
  }

  // Normalize pixel values to 0-255 range
  normalize(image) {
    const height = image.length;
    const width = image[0].length;
    
    // Find min and max values
    let min = Infinity;
    let max = -Infinity;
    
    for (let i = 0; i < height; i++) {
      for (let j = 0; j < width; j++) {
        min = Math.min(min, image[i][j]);
        max = Math.max(max, image[i][j]);
      }
    }
    
    // Normalize to 0-255
    const range = max - min;
    const normalized = [];
    
    for (let i = 0; i < height; i++) {
      const row = [];
      for (let j = 0; j < width; j++) {
        const normalizedValue = range !== 0 ? 
          Math.round(((image[i][j] - min) / range) * 255) : 0;
        row.push(normalizedValue);
      }
      normalized.push(row);
    }
    
    return normalized;
  }

  // Thresholding (convert to binary image)
  threshold(image, thresholdValue = 128) {
    const binary = [];
    const height = image.length;
    const width = image[0].length;
    
    for (let i = 0; i < height; i++) {
      const row = [];
      for (let j = 0; j < width; j++) {
        const value = image[i][j] >= thresholdValue ? 255 : 0;
        row.push(value);
      }
      binary.push(row);
    }
    
    return binary;
  }

  // Histogram equalization
  histogramEqualization(image) {
    const height = image.length;
    const width = image[0].length;
    const totalPixels = height * width;
    
    // Calculate histogram
    const histogram = new Array(256).fill(0);
    for (let i = 0; i < height; i++) {
      for (let j = 0; j < width; j++) {
        histogram[image[i][j]]++;
      }
    }
    
    // Calculate cumulative distribution function
    const cdf = new Array(256).fill(0);
    cdf[0] = histogram[0];
    for (let i = 1; i < 256; i++) {
      cdf[i] = cdf[i - 1] + histogram[i];
    }
    
    // Normalize CDF
    const cdfMin = cdf.find(val => val > 0);
    const normalizedCdf = new Array(256);
    for (let i = 0; i < 256; i++) {
      normalizedCdf[i] = Math.round(((cdf[i] - cdfMin) / (totalPixels - cdfMin)) * 255);
    }
    
    // Apply histogram equalization
    const equalized = [];
    for (let i = 0; i < height; i++) {
      const row = [];
      for (let j = 0; j < width; j++) {
        row.push(normalizedCdf[image[i][j]]);
      }
      equalized.push(row);
    }
    
    return equalized;
  }
}

class SimpleImageClassifier {
  constructor() {
    // Simple template matching for basic shape recognition
    this.templates = {
      'square': [
        [1, 1, 1, 1, 1],
        [1, 0, 0, 0, 1],
        [1, 0, 0, 0, 1],
        [1, 0, 0, 0, 1],
        [1, 1, 1, 1, 1]
      ],
      'circle': [
        [0, 0, 1, 0, 0],
        [0, 1, 1, 1, 0],
        [1, 1, 1, 1, 1],
        [0, 1, 1, 1, 0],
        [0, 0, 1, 0, 0]
      ],
      'triangle': [
        [0, 0, 1, 0, 0],
        [0, 1, 1, 1, 0],
        [1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0]
      ]
    };
  }

  // Template matching using normalized cross-correlation
  templateMatch(image, template) {
    const imageHeight = image.length;
    const imageWidth = image[0].length;
    const templateHeight = template.length;
    const templateWidth = template[0].length;
    
    let maxCorrelation = -Infinity;
    let bestMatch = { x: 0, y: 0 };
    
    // Slide template over image
    for (let i = 0; i <= imageHeight - templateHeight; i++) {
      for (let j = 0; j <= imageWidth - templateWidth; j++) {
        // Calculate correlation at this position
        let correlation = 0;
        let templateSum = 0;
        let imageSum = 0;
        let templateSumSq = 0;
        let imageSumSq = 0;
        
        for (let ti = 0; ti < templateHeight; ti++) {
          for (let tj = 0; tj < templateWidth; tj++) {
            const imageVal = image[i + ti][j + tj];
            const templateVal = template[ti][tj];
            
            correlation += imageVal * templateVal;
            templateSum += templateVal;
            imageSum += imageVal;
            templateSumSq += templateVal * templateVal;
            imageSumSq += imageVal * imageVal;
          }
        }
        
        // Normalize correlation
        const numerator = correlation - (templateSum * imageSum) / (templateHeight * templateWidth);
        const denominator = Math.sqrt(
          (templateSumSq - templateSum * templateSum / (templateHeight * templateWidth)) *
          (imageSumSq - imageSum * imageSum / (templateHeight * templateWidth))
        );
        
        const normalizedCorrelation = denominator !== 0 ? numerator / denominator : 0;
        
        if (normalizedCorrelation > maxCorrelation) {
          maxCorrelation = normalizedCorrelation;
          bestMatch = { x: j, y: i };
        }
      }
    }
    
    return { correlation: maxCorrelation, position: bestMatch };
  }

  // Classify image based on template matching
  classify(image) {
    let bestMatch = { template: null, correlation: -Infinity };
    
    // Try each template
    for (const [name, template] of Object.entries(this.templates)) {
      const match = this.templateMatch(image, template);
      if (match.correlation > bestMatch.correlation) {
        bestMatch = { template: name, correlation: match.correlation };
      }
    }
    
    return bestMatch;
  }
}

// Generate sample image data
function generateSampleImage(height = 10, width = 10) {
  // Create a simple RGB image with a square shape
  const image = [];
  
  for (let i = 0; i < height; i++) {
    const row = [];
    for (let j = 0; j < width; j++) {
      // Create a square in the center
      if (i >= 3 && i <= 6 && j >= 3 && j <= 6) {
        // Inside the square - white
        row.push([255, 255, 255]);
      } else {
        // Outside the square - black
        row.push([0, 0, 0]);
      }
    }
    image.push(row);
  }
  
  return image;
}

// Demonstration of computer vision
function demonstrateComputerVision() {
  console.log("Computer Vision Basics Implementation in JavaScript");
  console.log("==========================================");

  // Generate sample image
  console.log("\n1. Generating sample image...");
  const sampleImage = generateSampleImage(10, 10);
  console.log("Sample image (10x10 RGB):");
  for (let i = 0; i < Math.min(5, sampleImage.length); i++) {
    let row = "";
    for (let j = 0; j < Math.min(5, sampleImage[i].length); j++) {
      const pixel = sampleImage[i][j];
      // Represent white pixels as '██' and black pixels as '░░'
      row += pixel[0] === 255 ? "██" : "░░";
    }
    console.log(row);
  }
  
  // Image processing
  console.log("\n2. Image Processing:");
  const processor = new ImageProcessor();
  
  // Convert to grayscale
  const grayscale = processor.rgbToGrayscale(sampleImage);
  console.log("Grayscale conversion completed");
  console.log("Sample grayscale values (first row):", grayscale[0].slice(0, 5));
  
  // Apply Gaussian blur
  const blurred = processor.gaussianBlur(grayscale);
  console.log("Gaussian blur applied");
  console.log("Sample blurred values (first row):", blurred[0].slice(0, 5));
  
  // Edge detection
  const edges = processor.detectEdges(grayscale);
  console.log("Edge detection completed");
  console.log("Sample edge values (first row):", edges[0].slice(0, 5));
  
  // Normalize edges
  const normalizedEdges = processor.normalize(edges);
  console.log("Edges normalized to 0-255 range");
  console.log("Sample normalized edge values (first row):", normalizedEdges[0].slice(0, 5));
  
  // Thresholding
  const binary = processor.threshold(normalizedEdges, 50);
  console.log("Thresholding applied (threshold=50)");
  console.log("Sample binary values (first row):", binary[0].slice(0, 5));
  
  // Histogram equalization
  const equalized = processor.histogramEqualization(grayscale);
  console.log("Histogram equalization applied");
  console.log("Sample equalized values (first row):", equalized[0].slice(0, 5));
  
  // Simple image classification
  console.log("\n3. Simple Image Classification:");
  const classifier = new SimpleImageClassifier();
  
  // Create test images
  const squareImage = [
    [0, 0, 0, 255, 255, 255, 0, 0, 0],
    [0, 0, 0, 255, 0, 255, 0, 0, 0],
    [0, 0, 0, 255, 0, 255, 0, 0, 0],
    [255, 255, 255, 255, 0, 255, 255, 255, 255],
    [255, 0, 0, 0, 0, 0, 0, 0, 255],
    [255, 255, 255, 255, 255, 255, 255, 255, 255]
  ];
  
  const circleImage = [
    [0, 0, 0, 0, 255, 0, 0, 0, 0],
    [0, 0, 255, 255, 255, 255, 255, 0, 0],
    [0, 255, 255, 255, 255, 255, 255, 255, 0],
    [0, 255, 255, 255, 255, 255, 255, 255, 0],
    [255, 255, 255, 255, 255, 255, 255, 255, 255],
    [0, 255, 255, 255, 255, 255, 255, 255, 0],
    [0, 255, 255, 255, 255, 255, 255, 255, 0],
    [0, 0, 255, 255, 255, 255, 255, 0, 0],
    [0, 0, 0, 0, 255, 0, 0, 0, 0]
  ];
  
  // Classify images
  const squareResult = classifier.classify(squareImage);
  console.log("Square image classification:");
  console.log(`  Best match: ${squareResult.template} (correlation: ${squareResult.correlation.toFixed(4)})`);
  
  const circleResult = classifier.classify(circleImage);
  console.log("Circle image classification:");
  console.log(`  Best match: ${circleResult.template} (correlation: ${circleResult.correlation.toFixed(4)})`);
  
  // Show template matching details
  console.log("\n4. Template Matching Details:");
  console.log("Available templates:", Object.keys(classifier.templates));
  console.log("Template size:", classifier.templates.square.length, "x", classifier.templates.square[0].length);
  
  // Demonstrate convolution with different kernels
  console.log("\n5. Convolution Operations:");
  const simpleImage = [
    [100, 100, 100, 100],
    [100, 200, 200, 100],
    [100, 200, 200, 100],
    [100, 100, 100, 100]
  ];
  
  console.log("Simple test image:");
  simpleImage.forEach(row => console.log("  ", row));
  
  const edgeX = processor.convolve(simpleImage, processor.sobelX);
  console.log("Sobel X convolution result:");
  edgeX.forEach(row => console.log("  ", row));
  
  const edgeY = processor.convolve(simpleImage, processor.sobelY);
  console.log("Sobel Y convolution result:");
  edgeY.forEach(row => console.log("  ", row));
}

// Run demonstrations if this file is executed directly
if (typeof require !== 'undefined' && require.main === module) {
  demonstrateComputerVision();
}

// Export for use in other modules
if (typeof module !== 'undefined' && module.exports) {
  module.exports = { ImageProcessor, SimpleImageClassifier, generateSampleImage };
}