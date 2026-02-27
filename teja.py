"""
Image to Drawable Art Converter
Various styles optimized for robotic drawing
"""

import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt


class ImageToArt:
    """Convert photos to drawable line art in various styles"""
    
    def __init__(self, image_path):
        self.original = cv2.imread(str(image_path))
        if self.original is None:
            raise ValueError(f"Could not load image from {image_path}")
        self.gray = cv2.cvtColor(self.original, cv2.COLOR_BGR2GRAY)
        
    def preprocess(self, target_width=400):
        """Resize and prepare image"""
        height, width = self.original.shape[:2]
        aspect_ratio = height / width
        new_height = int(target_width * aspect_ratio)
        
        resized = cv2.resize(self.original, (target_width, new_height))
        gray_resized = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        
        return resized, gray_resized
    
    def style_1_clean_edges(self, blur_size=5, canny_low=50, canny_high=150):
        """
        Clean edge detection - good for portraits with clear features
        Fast to draw, recognizable
        """
        _, gray = self.preprocess()
        
        # Reduce noise while preserving edges
        blurred = cv2.GaussianBlur(gray, (blur_size, blur_size), 0)
        
        # Edge detection
        edges = cv2.Canny(blurred, canny_low, canny_high)
        
        # Clean up with morphology
        kernel = np.ones((2, 2), np.uint8)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        return edges
    
    def style_2_pencil_sketch(self):
        """
        Pencil sketch effect - artistic and recognizable
        Based on dodge and burn technique
        """
        _, gray = self.preprocess()
        
        # Invert the image
        inverted = 255 - gray
        
        # Blur the inverted image
        blurred = cv2.GaussianBlur(inverted, (21, 21), 0)
        
        # Blend using color dodge
        def dodge(front, back):
            result = back * 255 / (255 - front + 1)
            result[result > 255] = 255
            return result.astype(np.uint8)
        
        sketch = dodge(blurred, gray)
        
        return sketch
    
    def style_3_contour_drawing(self, num_levels=8):
        """
        Contour-based drawing - like topographic maps
        Shows depth and features
        """
        _, gray = self.preprocess()
        
        # Blur for smoother contours
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Create contour levels
        output = np.zeros_like(gray)
        
        for i in range(num_levels):
            threshold = int(255 * (i + 1) / (num_levels + 1))
            _, binary = cv2.threshold(blurred, threshold, 255, cv2.THRESH_BINARY)
            
            # Find contours at this level
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, 
                                           cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(output, contours, -1, 255, 1)
        
        return output
    
    def style_4_structured_edges(self):
        """
        Structured edge detection - preserves important features
        Uses OpenCV's ximgproc module if available
        """
        _, gray = self.preprocess()
        
        # Bilateral filter preserves edges while smoothing
        filtered = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Adaptive threshold for varying lighting
        adaptive = cv2.adaptiveThreshold(
            filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
        
        # Invert so lines are white on black
        inverted = cv2.bitwise_not(adaptive)
        
        return inverted
    
    def style_5_artistic_edges(self, sigma=0.33):
        """
        Artistic edge detection with auto-tuned thresholds
        Good balance of detail and simplicity
        """
        _, gray = self.preprocess()
        
        # Compute median for auto-threshold
        v = np.median(gray)
        
        # Apply automatic Canny edge detection
        lower = int(max(0, (1.0 - sigma) * v))
        upper = int(min(255, (1.0 + sigma) * v))
        
        # Multiple blur sizes for different details
        edges = np.zeros_like(gray)
        
        for kernel_size in [3, 5, 7]:
            blurred = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)
            edge = cv2.Canny(blurred, lower, upper)
            edges = cv2.bitwise_or(edges, edge)
        
        return edges
    
    def style_6_simplified_portrait(self, face_emphasis=True):
        """
        Portrait-optimized: emphasizes facial features
        Uses face detection to focus on important regions
        """
        resized, gray = self.preprocess()
        
        # Detect face
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        # Create mask for face region
        mask = np.zeros_like(gray)
        if len(faces) > 0 and face_emphasis:
            for (x, y, w, h) in faces:
                # Expand face region slightly
                padding = int(0.3 * w)
                x1 = max(0, x - padding)
                y1 = max(0, y - padding)
                x2 = min(gray.shape[1], x + w + padding)
                y2 = min(gray.shape[0], y + h + padding)
                mask[y1:y2, x1:x2] = 255
        else:
            # If no face detected, use entire image
            mask[:] = 255
        
        # Apply stronger edge detection in face region
        bilateral = cv2.bilateralFilter(gray, 9, 75, 75)
        edges = cv2.Canny(bilateral, 30, 100)
        
        # Enhance face region
        face_edges = cv2.Canny(bilateral, 20, 80)
        mask_normalized = mask / 255.0
        
        # Blend: more edges in face region
        result = (edges * (1 - mask_normalized) + 
                  face_edges * mask_normalized).astype(np.uint8)
        
        return result
    
    def extract_contours(self, edges, min_area=50, simplification=0.001):
        """
        Extract and simplify contours for robotic drawing
        Returns list of simplified contours
        """
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, 
                                       cv2.CHAIN_APPROX_SIMPLE)
        
        simplified_contours = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > min_area:
                # Simplify contour
                epsilon = simplification * cv2.arcLength(contour, True)
                simplified = cv2.approxPolyDP(contour, epsilon, True)
                simplified_contours.append(simplified)
        
        return simplified_contours
    
    def visualize_contours(self, contours):
        """Draw contours on white canvas for visualization"""
        _, gray = self.preprocess()
        canvas = np.ones_like(gray) * 255
        
        cv2.drawContours(canvas, contours, -1, (0), 2)
        
        return canvas
    
    def compare_all_styles(self, output_dir="output"):
        """Generate all styles and save comparison"""
        Path(output_dir).mkdir(exist_ok=True)
        
        styles = {
            "1_clean_edges": self.style_1_clean_edges(),
            "2_pencil_sketch": self.style_2_pencil_sketch(),
            "3_contour_drawing": self.style_3_contour_drawing(),
            "4_structured_edges": self.style_4_structured_edges(),
            "5_artistic_edges": self.style_5_artistic_edges(),
            "6_simplified_portrait": self.style_6_simplified_portrait(),
        }
        
        # Create comparison figure
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.flatten()
        
        # Show original
        resized, _ = self.preprocess()
        axes[0].imshow(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
        axes[0].set_title("Original")
        axes[0].axis('off')
        
        # Show each style
        for idx, (name, img) in enumerate(styles.items(), 1):
            axes[idx].imshow(img, cmap='gray')
            axes[idx].set_title(name.replace('_', ' ').title())
            axes[idx].axis('off')
            
            # Save individual images
            cv2.imwrite(f"{output_dir}/{name}.png", img)
        
        # Hide last subplot
        axes[-1].axis('off')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/comparison.png", dpi=150, bbox_inches='tight')
        print(f"✓ Saved comparison to {output_dir}/comparison.png")
        
        return styles


def demo_with_sample_image():
    """Demo function - download a sample image and test all styles"""
    print("Creating demo with sample portrait...")
    
    # Create a sample test image (simple face sketch)
    sample = np.ones((400, 300, 3), dtype=np.uint8) * 255
    
    # Draw a simple face for testing
    cv2.ellipse(sample, (150, 200), (80, 100), 0, 0, 360, (100, 100, 100), 2)  # Face
    cv2.ellipse(sample, (120, 180), (15, 20), 0, 0, 360, (50, 50, 50), 2)  # Left eye
    cv2.ellipse(sample, (180, 180), (15, 20), 0, 0, 360, (50, 50, 50), 2)  # Right eye
    cv2.ellipse(sample, (150, 230), (30, 20), 0, 0, 180, (50, 50, 50), 2)  # Smile
    cv2.line(sample, (150, 200), (150, 220), (50, 50, 50), 2)  # Nose
    
    cv2.imwrite('sample_portrait.jpg', sample)
    
    # Process
    converter = ImageToArt('sample_portrait.jpg')
    converter.compare_all_styles()
    
    print("\n✓ Demo complete! Check the 'output' folder for results.")
    print("\nRecommended styles for robotic drawing:")
    print("  • Style 1 (Clean Edges): Fastest, clear features")
    print("  • Style 5 (Artistic Edges): Good balance")
    print("  • Style 6 (Simplified Portrait): Best for faces")


if __name__ == "__main__":
    converter = ImageToArt("image3.jpg")
    converter.compare_all_styles()
