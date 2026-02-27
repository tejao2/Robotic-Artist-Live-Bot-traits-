"""
Practical AI Line Art Pipeline for Robot Drawing
Using free/accessible tools without API keys
"""

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageOps
import json


class SimpleAIStyleLineart:
    """
    Simulates AI-style line art generation using computer vision
    Not as good as real AI, but demonstrates the concept
    """
    
    def photo_to_ai_style_lineart(self, image_path, style='cartoon'):
        """
        Generate AI-style line art without actual AI
        Uses advanced CV techniques to approximate AI output
        """
        # Read image
        img = cv2.imread(image_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        if style == 'cartoon':
            return self._cartoon_style(gray)
        elif style == 'sketch':
            return self._sketch_style(gray)
        else:
            return self._minimal_style(gray)
    
    def _cartoon_style(self, gray):
        """
        Cartoon-like line art (simplified features)
        Mimics what Nano Banana would generate
        """
        # Bilateral filter to reduce texture while keeping edges
        bilateral = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Detect edges with lower threshold for cleaner look
        edges = cv2.Canny(bilateral, 30, 80)
        
        # Remove small noise
        kernel = np.ones((2, 2), np.uint8)
        cleaned = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
        
        # Thicken lines slightly (more cartoon-like)
        kernel = np.ones((2, 2), np.uint8)
        thickened = cv2.dilate(cleaned, kernel, iterations=1)
        
        return thickened
    
    def _sketch_style(self, gray):
        """
        Pencil sketch style (more detailed)
        """
        # Invert
        inverted = 255 - gray
        
        # Blur
        blurred = cv2.GaussianBlur(inverted, (21, 21), 0)
        
        # Dodge blend
        def dodge_blend(front, back):
            result = back * 255 / (255 - front + 1)
            result[result > 255] = 255
            return result.astype(np.uint8)
        
        sketch = dodge_blend(blurred, gray)
        
        # Convert to line art
        _, binary = cv2.threshold(sketch, 200, 255, cv2.THRESH_BINARY)
        inverted_binary = 255 - binary
        
        return inverted_binary
    
    def _minimal_style(self, gray):
        """
        Minimal continuous line style (fastest to draw)
        """
        # Strong bilateral filter for maximum simplification
        bilateral = cv2.bilateralFilter(gray, 13, 100, 100)
        
        # Adaptive threshold for clean regions
        adaptive = cv2.adaptiveThreshold(
            bilateral, 255, 
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
        
        # Invert
        inverted = 255 - adaptive
        
        # Remove small details
        kernel = np.ones((3, 3), np.uint8)
        cleaned = cv2.morphologyEx(inverted, cv2.MORPH_OPEN, kernel)
        
        return cleaned


class AIStyleRobotPipeline:
    """
    Complete pipeline mimicking AI line art approach
    """
    
    def __init__(self):
        self.line_art_generator = SimpleAIStyleLineart()
    
    def process_for_demo(self, photo_path, style='cartoon', 
                         output_size=(400, 600)):
        """
        Complete processing pipeline
        Returns line art and robot-ready paths
        """
        print(f"Processing {photo_path} with {style} style...")
        
        # Resize photo
        img = cv2.imread(photo_path)
        h, w = img.shape[:2]
        aspect = h / w
        new_h = int(output_size[0] * aspect)
        resized = cv2.resize(img, (output_size[0], new_h))
        
        # Save resized for processing
        temp_path = 'temp_resized.jpg'
        cv2.imwrite(temp_path, resized)
        
        # Generate AI-style line art
        line_art = self.line_art_generator.photo_to_ai_style_lineart(
            temp_path, style=style
        )
        
        # Extract contours
        contours = self._extract_clean_contours(line_art)
        
        # Simplify aggressively (AI output is already simplified)
        simplified = self._minimal_simplification(contours)
        
        # Optimize path
        optimized = self._optimize_drawing_order(simplified)
        
        # Stats
        total_points = sum(len(c) for c in optimized)
        est_time = total_points * 0.08 / 60  # 0.08 sec per point
        
        print(f"✓ Generated {len(optimized)} paths")
        print(f"  Total points: {total_points}")
        print(f"  Estimated draw time: {est_time:.1f} minutes")
        
        return line_art, optimized, resized.shape[:2]
    
    def _extract_clean_contours(self, line_art):
        """Extract contours from clean line art"""
        contours, _ = cv2.findContours(
            line_art,
            cv2.RETR_LIST,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        # Filter tiny contours
        filtered = [c for c in contours if cv2.contourArea(c) > 15]
        
        return filtered
    
    def _minimal_simplification(self, contours):
        """
        Minimal simplification since AI already simplified
        Much more aggressive than traditional approach
        """
        simplified = []
        for contour in contours:
            # Very aggressive simplification
            epsilon = 0.003 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            if len(approx) > 2:
                simplified.append(approx)
        
        return simplified
    
    def _optimize_drawing_order(self, contours):
        """Greedy nearest-neighbor path optimization"""
        if not contours:
            return []
        
        ordered = [contours[0]]
        remaining = list(contours[1:])
        
        while remaining:
            last_point = ordered[-1][-1][0]
            
            min_dist = float('inf')
            nearest_idx = 0
            
            for idx, contour in enumerate(remaining):
                dist = np.linalg.norm(last_point - contour[0][0])
                if dist < min_dist:
                    min_dist = dist
                    nearest_idx = idx
            
            ordered.append(remaining.pop(nearest_idx))
        
        return ordered
    
    def save_for_niryo(self, contours, image_size, filename='robot_paths.json',
                       workspace_mm=(200, 200)):
        """Save robot-ready coordinate file"""
        h, w = image_size
        work_w, work_h = workspace_mm
        margin = 20
        
        # Scale to workspace
        available_w = work_w - 2 * margin
        available_h = work_h - 2 * margin
        scale = min(available_w / w, available_h / h)
        
        # Convert to robot coordinates
        robot_paths = []
        for contour in contours:
            path = []
            for point in contour:
                x, y = point[0]
                robot_x = (x * scale) - (work_w / 2) + margin
                robot_y = (work_h / 2) - (y * scale) - margin
                path.append([float(robot_x), float(robot_y)])
            robot_paths.append(path)
        
        # Create output data
        output = {
            'paths': robot_paths,
            'workspace_mm': list(workspace_mm),
            'scale': float(scale),
            'total_paths': len(robot_paths),
            'total_points': sum(len(p) for p in robot_paths),
            'estimated_time_minutes': sum(len(p) for p in robot_paths) * 0.08 / 60
        }
        
        # Save
        with open(filename, 'w') as f:
            json.dump(output, f, indent=2)
        
        print(f"\n✓ Saved to {filename}")
        print(f"  Ready for Niryo Ned2!")
        
        return output
    
    def visualize(self, line_art, contours, image_size, output_path):
        """Create visualization"""
        h, w = image_size
        
        # Show line art
        vis_lineart = cv2.cvtColor(line_art, cv2.COLOR_GRAY2BGR)
        
        # Show contours with drawing order
        vis_paths = np.ones((h, w, 3), dtype=np.uint8) * 255
        
        num_contours = len(contours)
        for idx, contour in enumerate(contours):
            # Color gradient (blue to red showing draw order)
            color_val = int(255 * idx / max(num_contours - 1, 1))
            color = (255 - color_val, 0, color_val)
            cv2.drawContours(vis_paths, [contour], -1, color, 2)
        
        # Combine
        combined = np.hstack([vis_lineart, vis_paths])
        cv2.imwrite(output_path, combined)
        print(f"✓ Saved visualization to {output_path}")


def demo_comparison():
    """
    Compare all styles and show the AI-like approach
    """
    print("=" * 70)
    print("AI-Style Line Art for Robot Drawing - Demo")
    print("=" * 70)
    
    # Create test image
    print("\n1. Creating test portrait...")
    sample = np.ones((600, 400, 3), dtype=np.uint8) * 240
    
    # Draw detailed face
    cv2.ellipse(sample, (200, 250), (100, 130), 0, 0, 360, (80, 80, 80), 3)
    cv2.ellipse(sample, (170, 230), (20, 25), 0, 0, 360, (50, 50, 50), 3)
    cv2.circle(sample, (170, 230), 8, (30, 30, 30), -1)
    cv2.ellipse(sample, (230, 230), (20, 25), 0, 0, 360, (50, 50, 50), 3)
    cv2.circle(sample, (230, 230), 8, (30, 30, 30), -1)
    cv2.ellipse(sample, (200, 280), (40, 25), 0, 0, 180, (50, 50, 50), 3)
    cv2.line(sample, (200, 250), (200, 270), (50, 50, 50), 3)
    
    # Add hair
    for i in range(10):
        x = 100 + i * 20
        cv2.line(sample, (x, 140), (x + 10, 120), (60, 60, 60), 2)
    
    cv2.imwrite('demo_photo.jpg', sample)
    print("   ✓ Created demo_photo.jpg")
    
    # Test each style
    styles = {
        'minimal': 'FASTEST - Continuous line style (~1 min)',
        'cartoon': 'RECOMMENDED - Clean cartoon style (~2 min)',
        'sketch': 'DETAILED - Sketch style (~3 min)'
    }
    
    pipeline = AIStyleRobotPipeline()
    
    results = []
    
    for style_name, description in styles.items():
        print(f"\n2. Processing with {style_name} style")
        print(f"   {description}")
        
        line_art, contours, img_size = pipeline.process_for_demo(
            'image5.jpeg',
            style=style_name
        )
        
        # Save outputs
        output_filename = f'robot_paths_{style_name}.json'
        robot_data = pipeline.save_for_niryo(
            contours, img_size, output_filename
        )
        
        # Visualize
        vis_filename = f'comparison_{style_name}.png'
        pipeline.visualize(line_art, contours, img_size, vis_filename)
        
        results.append({
            'style': style_name,
            'paths': robot_data['total_paths'],
            'points': robot_data['total_points'],
            'time': robot_data['estimated_time_minutes']
        })
    
    # Summary
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    print(f"{'Style':<15} {'Paths':<10} {'Points':<10} {'Est. Time':<15}")
    print("-" * 70)
    for r in results:
        print(f"{r['style']:<15} {r['paths']:<10} {r['points']:<10} {r['time']:.1f} min")
    
    print("\n" + "=" * 70)
    print("RECOMMENDATIONS FOR YOUR DEMO")
    print("=" * 70)
    print("\n🎯 For SPEED (crowds, quick demos):")
    print("   Use 'minimal' style - ~1 minute drawings")
    print("\n⭐ For BALANCE (recommended):")
    print("   Use 'cartoon' style - ~2 minute drawings")
    print("\n🎨 For QUALITY (exhibitions, slow pace):")
    print("   Use 'sketch' style - ~3 minute drawings")
    
    print("\n💡 NEXT STEP:")
    print("   Get a real AI service (Nano Banana/Gemini API)")
    print("   for even BETTER quality and FASTER drawing!")
    print("   - Points could drop to 200-400 (30-60 sec drawings)")
    print("   - Much cleaner, more artistic results")
    print("   - Cost: ~$0.02 per drawing")
    print("=" * 70)


if __name__ == "__main__":
    demo_comparison()