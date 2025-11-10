"""
Computer Vision Implementation with Python
Week 11: Computer Vision
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Handle optional OpenCV dependency with type checking guard
try:
    import cv2  # type: ignore
    OPENCV_AVAILABLE = True
except ImportError:
    # Define a dummy cv2 module to satisfy static analysis
    import types
    cv2 = types.ModuleType('cv2')
    OPENCV_AVAILABLE = False
    print("Warning: OpenCV (cv2) not found. Some features will be disabled.")
    print("To install OpenCV, run: pip install opencv-python")


class ImageProcessor:
    """Basic image processing operations"""
    
    @staticmethod
    def rgb_to_grayscale(image):
        """Convert RGB image to grayscale"""
        if len(image.shape) == 3:
            # Weighted average for grayscale conversion
            return np.dot(image[...,:3], [0.299, 0.587, 0.114])
        return image
    
    @staticmethod
    def gaussian_blur(image, kernel_size=5):
        """Apply Gaussian blur"""
        if not OPENCV_AVAILABLE:
            print("Gaussian blur requires OpenCV. Feature disabled.")
            return image
            
        # Use cv2 directly since it's either the real module or a dummy
        if len(image.shape) == 3:
            return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
        else:
            return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    
    @staticmethod
    def edge_detection(image):
        """Detect edges using Canny edge detector"""
        if not OPENCV_AVAILABLE:
            print("Edge detection requires OpenCV. Feature disabled.")
            return image
            
        if len(image.shape) == 3:
            gray = ImageProcessor.rgb_to_grayscale(image)
        else:
            gray = image
        return cv2.Canny(gray.astype(np.uint8), 100, 200)
    
    @staticmethod
    def histogram_equalization(image):
        """Apply histogram equalization"""
        if not OPENCV_AVAILABLE:
            print("Histogram equalization requires OpenCV. Feature disabled.")
            return image
            
        if len(image.shape) == 3:
            # Convert to YUV and equalize Y channel
            yuv = cv2.cvtColor(image, cv2.COLOR_RGB2YUV)
            yuv[:,:,0] = cv2.equalizeHist(yuv[:,:,0])
            return cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB)
        else:
            return cv2.equalizeHist(image)
    
    @staticmethod
    def threshold(image, threshold_value=128):
        """Apply thresholding"""
        if not OPENCV_AVAILABLE:
            print("Thresholding requires OpenCV. Feature disabled.")
            return image
            
        if len(image.shape) == 3:
            gray = ImageProcessor.rgb_to_grayscale(image)
        else:
            gray = image
        _, binary = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY)
        return binary


class ImageClassifier:
    """Simple image classifier using color histograms"""
    
    def __init__(self):
        self.classes = {}
    
    def extract_features(self, image):
        """Extract color histogram features"""
        if not OPENCV_AVAILABLE:
            print("Feature extraction requires OpenCV. Feature disabled.")
            return np.array([])
            
        if len(image.shape) == 3:
            # Calculate histograms for each channel
            hist_r = cv2.calcHist([image], [0], None, [32], [0, 256])
            hist_g = cv2.calcHist([image], [1], None, [32], [0, 256])
            hist_b = cv2.calcHist([image], [2], None, [32], [0, 256])
            # Concatenate and normalize
            features = np.concatenate([hist_r, hist_g, hist_b]).flatten()
            return features / np.sum(features)
        else:
            # Grayscale image
            hist = cv2.calcHist([image], [0], None, [32], [0, 256])
            features = hist.flatten()
            return features / np.sum(features)
    
    def train(self, images, labels):
        """Train the classifier"""
        features = []
        for image in images:
            feat = self.extract_features(image)
            if feat.size > 0:  # Only add if features were extracted successfully
                features.append(feat)
        
        if not features:
            print("No features extracted. Training skipped.")
            return
            
        features = np.array(features)
        self.classes = {}
        
        # Simple nearest neighbor approach
        for i, label in enumerate(labels):
            if label not in self.classes:
                self.classes[label] = []
            self.classes[label].append(features[i])
    
    def predict(self, image):
        """Predict class for an image"""
        if not OPENCV_AVAILABLE or not self.classes:
            return None, float('inf') if OPENCV_AVAILABLE else 0
            
        feat = self.extract_features(image)
        if feat.size == 0:
            return None, float('inf')
            
        best_label = None
        best_distance = float('inf')
        
        for label, class_features in self.classes.items():
            # Find minimum distance to any training sample
            for train_feat in class_features:
                distance = np.linalg.norm(feat - train_feat)
                if distance < best_distance:
                    best_distance = distance
                    best_label = label
        
        return best_label, best_distance


def generate_sample_image(height=100, width=100):
    """Generate sample image with shapes"""
    # Create a black image
    image = np.zeros((height, width, 3), dtype=np.uint8)
    
    if OPENCV_AVAILABLE:
        # Add a red square
        cv2.rectangle(image, (20, 20), (50, 50), (255, 0, 0), -1)
        
        # Add a green circle
        cv2.circle(image, (70, 30), 15, (0, 255, 0), -1)
        
        # Add a blue triangle
        points = np.array([[40, 70], [60, 90], [20, 90]], np.int32)
        cv2.fillPoly(image, [points], (0, 0, 255))
    else:
        # Fallback: create simple patterns without OpenCV
        # Red square
        image[20:51, 20:51] = [255, 0, 0]
        # Green circle (approximated as a square)
        image[25:40, 65:80] = [0, 255, 0]
        # Blue triangle (approximated as a rectangle)
        image[70:90, 30:50] = [0, 0, 255]
    
    return image


class ComputerVisionDemo:
    """Computer Vision demonstrations"""
    
    @staticmethod
    def basic_image_processing():
        """Demonstrate basic image processing operations"""
        print("Basic Image Processing:")
        print("-" * 25)
        
        # Generate sample image
        image = generate_sample_image(100, 100)
        print(f"Generated sample image of shape {image.shape}")
        
        # Convert to grayscale
        grayscale = ImageProcessor.rgb_to_grayscale(image)
        print("Converted to grayscale")
        
        # Apply Gaussian blur
        blurred = ImageProcessor.gaussian_blur(image)
        print("Applied Gaussian blur")
        
        # Edge detection
        edges = ImageProcessor.edge_detection(image)
        print("Performed edge detection")
        
        # Histogram equalization
        equalized = ImageProcessor.histogram_equalization(image)
        print("Applied histogram equalization")
        
        # Thresholding
        thresholded = ImageProcessor.threshold(image, 128)
        print("Applied thresholding")
        
        # Only visualize if matplotlib is available and we have meaningful data
        if OPENCV_AVAILABLE:
            # Visualize results
            fig, axes = plt.subplots(2, 3, figsize=(12, 8))
            
            axes[0, 0].imshow(image)
            axes[0, 0].set_title('Original')
            axes[0, 0].axis('off')
            
            axes[0, 1].imshow(grayscale, cmap='gray')
            axes[0, 1].set_title('Grayscale')
            axes[0, 1].axis('off')
            
            axes[0, 2].imshow(blurred)
            axes[0, 2].set_title('Blurred')
            axes[0, 2].axis('off')
            
            axes[1, 0].imshow(edges, cmap='gray')
            axes[1, 0].set_title('Edges')
            axes[1, 0].axis('off')
            
            axes[1, 1].imshow(equalized)
            axes[1, 1].set_title('Equalized')
            axes[1, 1].axis('off')
            
            axes[1, 2].imshow(thresholded, cmap='gray')
            axes[1, 2].set_title('Thresholded')
            axes[1, 2].axis('off')
            
            plt.tight_layout()
            plt.show()
        else:
            print("Visualization requires OpenCV. Results will not be displayed.")
        
        return image, grayscale, blurred, edges, equalized, thresholded
    
    @staticmethod
    def image_classification():
        """Demonstrate simple image classification"""
        print("\n\nSimple Image Classification:")
        print("-" * 30)
        
        if not OPENCV_AVAILABLE:
            print("Image classification requires OpenCV. Feature disabled.")
            return None
            
        # Generate training data
        # Class 1: Images with red squares
        red_images = []
        for i in range(10):
            img = np.zeros((50, 50, 3), dtype=np.uint8)
            # Add red square with some variation
            size = 20 + np.random.randint(-5, 5)
            cv2.rectangle(img, (10, 10), (10+size, 10+size), 
                         (255, np.random.randint(0, 50), np.random.randint(0, 50)), -1)
            red_images.append(img)
        
        # Class 2: Images with blue circles
        blue_images = []
        for i in range(10):
            img = np.zeros((50, 50, 3), dtype=np.uint8)
            # Add blue circle with some variation
            center_x = 25 + np.random.randint(-5, 5)
            center_y = 25 + np.random.randint(-5, 5)
            radius = 10 + np.random.randint(-3, 3)
            cv2.circle(img, (center_x, center_y), radius,
                      (np.random.randint(0, 50), np.random.randint(0, 50), 255), -1)
            blue_images.append(img)
        
        # Combine training data
        train_images = red_images + blue_images
        train_labels = ['red_square'] * len(red_images) + ['blue_circle'] * len(blue_images)
        
        print(f"Generated {len(train_images)} training images")
        print(f"Classes: {set(train_labels)}")
        
        # Train classifier
        classifier = ImageClassifier()
        classifier.train(train_images, train_labels)
        print("Trained image classifier")
        
        # Test classification
        test_image = np.zeros((50, 50, 3), dtype=np.uint8)
        cv2.rectangle(test_image, (15, 15), (35, 35), (255, 0, 0), -1)
        
        prediction, distance = classifier.predict(test_image)
        print(f"Test image prediction: {prediction} (distance: {distance:.4f})")
        
        # Test with another image
        test_image2 = np.zeros((50, 50, 3), dtype=np.uint8)
        cv2.circle(test_image2, (25, 25), 12, (0, 0, 255), -1)
        
        prediction2, distance2 = classifier.predict(test_image2)
        print(f"Test image 2 prediction: {prediction2} (distance: {distance2:.4f})")
        
        return classifier
    
    @staticmethod
    def feature_extraction():
        """Demonstrate feature extraction"""
        print("\n\nFeature Extraction:")
        print("-" * 20)
        
        if not OPENCV_AVAILABLE:
            print("Feature extraction requires OpenCV. Feature disabled.")
            return None, None, None
            
        # Generate sample image
        image = generate_sample_image(100, 100)
        
        # Extract color histograms
        hist_r = cv2.calcHist([image], [0], None, [32], [0, 256])
        hist_g = cv2.calcHist([image], [1], None, [32], [0, 256])
        hist_b = cv2.calcHist([image], [2], None, [32], [0, 256])
        
        print("Extracted color histograms:")
        print(f"  Red histogram shape: {hist_r.shape}")
        print(f"  Green histogram shape: {hist_g.shape}")
        print(f"  Blue histogram shape: {hist_b.shape}")
        
        # Visualize histograms
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 3, 1)
        plt.plot(hist_r, color='red')
        plt.title('Red Channel Histogram')
        plt.xlabel('Intensity')
        plt.ylabel('Frequency')
        
        plt.subplot(1, 3, 2)
        plt.plot(hist_g, color='green')
        plt.title('Green Channel Histogram')
        plt.xlabel('Intensity')
        plt.ylabel('Frequency')
        
        plt.subplot(1, 3, 3)
        plt.plot(hist_b, color='blue')
        plt.title('Blue Channel Histogram')
        plt.xlabel('Intensity')
        plt.ylabel('Frequency')
        
        plt.tight_layout()
        plt.show()
        
        return hist_r, hist_g, hist_b


def demonstrate_computer_vision():
    """Demonstrate computer vision concepts"""
    # Basic image processing
    ComputerVisionDemo.basic_image_processing()
    
    # Image classification
    ComputerVisionDemo.image_classification()
    
    # Feature extraction
    ComputerVisionDemo.feature_extraction()


if __name__ == "__main__":
    demonstrate_computer_vision()