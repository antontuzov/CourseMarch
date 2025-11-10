"""
Object Detection Implementation with Python
Week 11: Computer Vision
"""

import numpy as np
import matplotlib.pyplot as plt


class BoundingBox:
    """Bounding box class for object detection"""
    
    def __init__(self, x, y, width, height, confidence=1.0, label="object"):
        self.x = int(x)           # Top-left x coordinate
        self.y = int(y)           # Top-left y coordinate
        self.width = int(width)   # Width of bounding box
        self.height = int(height) # Height of bounding box
        self.confidence = float(confidence) # Confidence score
        self.label = label   # Object label
    
    def area(self):
        """Calculate area of bounding box"""
        return self.width * self.height
    
    def iou(self, other):
        """Calculate intersection over union (IoU) with another bounding box"""
        # Calculate intersection coordinates
        x1 = max(self.x, other.x)
        y1 = max(self.y, other.y)
        x2 = min(self.x + self.width, other.x + other.width)
        y2 = min(self.y + self.height, other.y + other.height)
        
        # Calculate intersection area
        intersection_area = max(0, x2 - x1) * max(0, y2 - y1)
        
        # Calculate union area
        union_area = self.area() + other.area() - intersection_area
        
        # Return IoU
        return float(intersection_area / union_area if union_area > 0 else 0)
    
    def contains(self, other):
        """Check if this bounding box contains another"""
        return (self.x <= other.x and
                self.y <= other.y and
                self.x + self.width >= other.x + other.width and
                self.y + self.height >= other.y + other.height)
    
    def overlaps(self, other):
        """Check if this bounding box overlaps with another"""
        return (self.x < other.x + other.width and
                self.x + self.width > other.x and
                self.y < other.y + other.height and
                self.y + self.height > other.y)


class SimpleObjectDetector:
    """Simple object detector using color-based segmentation"""
    
    def __init__(self):
        # Define color ranges for detection (simplified)
        self.color_ranges = {
            'red': ([0, 0, 100], [100, 100, 255]),
            'green': ([0, 100, 0], [100, 255, 100]),
            'blue': ([100, 0, 0], [255, 100, 100]),
            'yellow': ([0, 100, 100], [100, 255, 255])
        }
    
    def detect_by_color(self, image):
        """Detect objects by color matching"""
        detections = []
        height, width = image.shape[:2]
        
        # For each color range
        for label, (lower, upper) in self.color_ranges.items():
            # Create mask for this color (simplified)
            mask = np.zeros((height, width), dtype=bool)
            
            for i in range(height):
                for j in range(width):
                    pixel = image[i, j]
                    if (lower[0] <= pixel[0] <= upper[0] and
                        lower[1] <= pixel[1] <= upper[1] and
                        lower[2] <= pixel[2] <= upper[2]):
                        mask[i, j] = True
            
            # Find connected components (simplified)
            if np.sum(mask) > 100:  # Minimum area threshold
                # Find bounding box of all masked pixels
                rows, cols = np.where(mask)
                if len(rows) > 0:
                    x_min, x_max = np.min(cols), np.max(cols)
                    y_min, y_max = np.min(rows), np.max(rows)
                    
                    # Create bounding box
                    bbox_width = x_max - x_min
                    bbox_height = y_max - y_min
                    confidence = min(1.0, (bbox_width * bbox_height) / 10000.0)
                    # Convert NumPy scalar to Python float with type ignore
                    python_confidence = float(confidence)  # type: ignore
                    bbox = BoundingBox(x_min, y_min, bbox_width, bbox_height, python_confidence, label)
                    detections.append(bbox)
        
        return detections
    
    def non_max_suppression(self, boxes, iou_threshold=0.5):
        """Non-Maximum Suppression to remove duplicate detections"""
        # Sort boxes by confidence (descending)
        boxes.sort(key=lambda x: x.confidence, reverse=True)
        
        keep = []
        suppress = [False] * len(boxes)
        
        for i in range(len(boxes)):
            if suppress[i]:
                continue
            
            keep.append(boxes[i])
            
            # Suppress overlapping boxes
            for j in range(i + 1, len(boxes)):
                if suppress[j]:
                    continue
                
                iou = boxes[i].iou(boxes[j])
                if iou > iou_threshold:
                    suppress[j] = True
        
        return keep


class SlidingWindowDetector:
    """Sliding window object detector"""
    
    def __init__(self, window_size=64, stride=32):
        self.window_size = window_size
        self.stride = stride
    
    def detect(self, image, classifier):
        """Sliding window object detection"""
        height, width = image.shape[:2]
        detections = []
        
        # Slide window across image
        for y in range(0, height - self.window_size + 1, self.stride):
            for x in range(0, width - self.window_size + 1, self.stride):
                # Extract window
                window = image[y:y+self.window_size, x:x+self.window_size]
                
                # Classify window
                result = classifier.classify(window)
                
                # If confidence is high enough, create detection
                if result['confidence'] > 0.7:
                    # Convert NumPy scalar to Python float with type ignore
                    python_confidence = float(result['confidence'])  # type: ignore
                    bbox = BoundingBox(
                        x, y, self.window_size, self.window_size,
                        python_confidence,
                        result['label']
                    )
                    detections.append(bbox)
        
        return detections


class SimpleClassifier:
    """Simple template matching classifier"""
    
    def __init__(self):
        # Simple templates for classification
        self.templates = {
            'face': np.array([
                [0, 0, 1, 1, 1, 1, 1, 0, 0],
                [0, 1, 0, 0, 0, 0, 0, 1, 0],
                [1, 0, 2, 0, 0, 0, 2, 0, 1],
                [1, 0, 0, 0, 0, 0, 0, 0, 1],
                [1, 0, 2, 0, 0, 0, 2, 0, 1],
                [1, 0, 0, 2, 2, 2, 0, 0, 1],
                [0, 1, 0, 0, 0, 0, 0, 1, 0],
                [0, 0, 1, 1, 1, 1, 1, 0, 0]
            ]),
            'car': np.array([
                [0, 0, 0, 1, 1, 1, 1, 0, 0, 0],
                [0, 0, 1, 1, 1, 1, 1, 1, 0, 0],
                [0, 1, 1, 1, 1, 1, 1, 1, 1, 0],
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                [1, 1, 1, 2, 1, 1, 2, 1, 1, 1],
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                [0, 1, 1, 1, 1, 1, 1, 1, 1, 0],
                [0, 0, 1, 1, 1, 1, 1, 1, 0, 0]
            ])
        }
    
    def classify(self, image):
        """Simple template matching classifier"""
        best_match = {'label': 'unknown', 'confidence': 0.0}
        
        # Convert image to grayscale if needed
        if len(image.shape) == 3:
            # Simple grayscale conversion
            gray = np.mean(image, axis=2)
        else:
            gray = image
        
        # Resize image to standard size for comparison
        resized = np.array([[gray[i*gray.shape[0]//10, j*gray.shape[1]//10] 
                            for j in range(10)] for i in range(10)])
        
        # Normalize to 0-2 range for template matching
        normalized = np.round(resized / 85).astype(int)
        normalized = np.clip(normalized, 0, 2)
        
        # Try each template
        for label, template in self.templates.items():
            # Resize template to match image
            template_resized = np.array([[template[i*template.shape[0]//10, j*template.shape[1]//10] 
                                        for j in range(10)] for i in range(10)])
            
            # Calculate similarity
            matches = np.sum(normalized == template_resized)
            total = normalized.size
            confidence = matches / total
            
            if confidence > best_match['confidence']:
                # Convert NumPy scalar to Python float with type ignore
                python_confidence = float(confidence)  # type: ignore
                best_match = {'label': label, 'confidence': python_confidence}
        
        return best_match


def generate_sample_image_with_objects(height=200, width=200):
    """Generate sample image with objects"""
    # Create a background image
    image = np.full((height, width, 3), 50, dtype=np.uint8)  # Dark gray background
    
    # Add a red square object
    image[20:60, 20:60] = [255, 0, 0]
    
    # Add a blue circle object (approximated with a square)
    image[25:75, 125:175] = [0, 0, 255]
    
    # Add a green rectangle
    image[120:160, 80:140] = [0, 255, 0]
    
    # Add a yellow triangle (approximated)
    for i in range(40):
        for j in range(80):
            if abs(j - 40) <= i and 150+i < height and 10+j < width:
                image[150+i, 10+j] = [255, 255, 0]
    
    return image


class ObjectDetectionDemo:
    """Object detection demonstrations"""
    
    @staticmethod
    def color_based_detection():
        """Demonstrate color-based object detection"""
        print("Color-Based Object Detection:")
        print("-" * 30)
        
        # Generate sample image
        image = generate_sample_image_with_objects(200, 200)
        print(f"Generated sample image of shape {image.shape}")
        
        # Create detector
        detector = SimpleObjectDetector()
        
        # Detect objects
        detections = detector.detect_by_color(image)
        print(f"Found {len(detections)} objects by color")
        
        # Show detections
        for i, detection in enumerate(detections):
            print(f"  {i+1}. {detection.label} at ({detection.x}, {detection.y}) "
                  f"size {detection.width}x{detection.height}, confidence: {detection.confidence:.2f}")
        
        # Apply Non-Maximum Suppression
        filtered_detections = detector.non_max_suppression(detections, 0.3)
        print(f"After NMS: {len(filtered_detections)} objects")
        
        # Show filtered detections
        for i, detection in enumerate(filtered_detections):
            print(f"  {i+1}. {detection.label} at ({detection.x}, {detection.y}) "
                  f"size {detection.width}x{detection.height}, confidence: {detection.confidence:.2f}")
        
        # Visualize results
        result_image = image.copy()
        for detection in filtered_detections:
            # Draw bounding box (simplified)
            for i in range(detection.x, min(detection.x + detection.width, result_image.shape[1])):
                if detection.y < result_image.shape[0]:
                    result_image[detection.y, i] = [255, 255, 255]  # Top edge
                if detection.y + detection.height - 1 < result_image.shape[0]:
                    result_image[detection.y + detection.height - 1, i] = [255, 255, 255]  # Bottom edge
            
            for i in range(detection.y, min(detection.y + detection.height, result_image.shape[0])):
                if detection.x < result_image.shape[1]:
                    result_image[i, detection.x] = [255, 255, 255]  # Left edge
                if detection.x + detection.width - 1 < result_image.shape[1]:
                    result_image[i, detection.x + detection.width - 1] = [255, 255, 255]  # Right edge
        
        plt.figure(figsize=(10, 5))
        
        plt.subplot(1, 2, 1)
        plt.imshow(image)
        plt.title('Original Image')
        plt.axis('off')
        
        plt.subplot(1, 2, 2)
        plt.imshow(result_image)
        plt.title('Detected Objects')
        plt.axis('off')
        
        plt.tight_layout()
        plt.show()
        
        return image, detections, filtered_detections
    
    @staticmethod
    def bounding_box_operations():
        """Demonstrate bounding box operations"""
        print("\n\nBounding Box Operations:")
        print("-" * 25)
        
        # Create sample bounding boxes
        box1 = BoundingBox(10, 10, 50, 50, 0.9, "object1")
        box2 = BoundingBox(30, 30, 50, 50, 0.8, "object2")
        
        print(f"Box 1: ({box1.x}, {box1.y}) {box1.width}x{box1.height}")
        print(f"Box 2: ({box2.x}, {box2.y}) {box2.width}x{box2.height}")
        
        iou = box1.iou(box2)
        print(f"IoU between boxes: {iou:.4f}")
        
        overlap = box1.overlaps(box2)
        print(f"Boxes overlap: {overlap}")
        
        contains = box1.contains(box2)
        print(f"Box 1 contains Box 2: {contains}")
        
        area1 = box1.area()
        area2 = box2.area()
        print(f"Box 1 area: {area1}")
        print(f"Box 2 area: {area2}")
        
        return box1, box2
    
    @staticmethod
    def sliding_window_detection():
        """Demonstrate sliding window detection"""
        print("\n\nSliding Window Detection:")
        print("-" * 25)
        
        # Generate a simple test image
        test_image = np.full((100, 100, 3), 100, dtype=np.uint8)  # Gray background
        
        # Add a simple face-like pattern
        # Face outline
        test_image[20:80, 30:70] = [255, 255, 255]
        # Eyes
        test_image[35:45, 35:45] = [0, 0, 0]
        test_image[35:45, 55:65] = [0, 0, 0]
        # Mouth
        test_image[55:65, 40:60] = [0, 0, 0]
        
        print("Created test image with face-like pattern")
        
        # Create detector and classifier
        sliding_detector = SlidingWindowDetector(32, 16)
        classifier = SimpleClassifier()
        
        # Detect objects
        detections = sliding_detector.detect(test_image, classifier)
        print(f"Sliding window found {len(detections)} detections")
        
        # Show detections
        for i, detection in enumerate(detections):
            print(f"  {i+1}. {detection.label} at ({detection.x}, {detection.y}) "
                  f"confidence: {detection.confidence:.2f}")
        
        # Visualize results
        result_image = test_image.copy()
        for detection in detections:
            # Draw bounding box (simplified)
            for i in range(detection.x, min(detection.x + detection.width, result_image.shape[1])):
                if detection.y < result_image.shape[0]:
                    result_image[detection.y, i] = [255, 0, 0]  # Top edge
                if detection.y + detection.height - 1 < result_image.shape[0]:
                    result_image[detection.y + detection.height - 1, i] = [255, 0, 0]  # Bottom edge
            
            for i in range(detection.y, min(detection.y + detection.height, result_image.shape[0])):
                if detection.x < result_image.shape[1]:
                    result_image[i, detection.x] = [255, 0, 0]  # Left edge
                if detection.x + detection.width - 1 < result_image.shape[1]:
                    result_image[i, detection.x + detection.width - 1] = [255, 0, 0]  # Right edge
        
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.imshow(test_image)
        plt.title('Original Test Image')
        plt.axis('off')
        
        plt.subplot(1, 2, 2)
        plt.imshow(result_image)
        plt.title('Sliding Window Detections')
        plt.axis('off')
        
        plt.tight_layout()
        plt.show()
        
        return test_image, detections


def demonstrate_object_detection():
    """Demonstrate object detection concepts"""
    # Color-based detection
    ObjectDetectionDemo.color_based_detection()
    
    # Bounding box operations
    ObjectDetectionDemo.bounding_box_operations()
    
    # Sliding window detection
    ObjectDetectionDemo.sliding_window_detection()


if __name__ == "__main__":
    demonstrate_object_detection()