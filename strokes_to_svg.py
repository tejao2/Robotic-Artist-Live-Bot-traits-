import json
import sys

def strokes_to_svg(input_file, output_file="output.svg", svg_width=800):
    with open(input_file, "r") as f:
        data = json.load(f)

    meta = data.get("meta", {})
    strokes = data.get("strokes", [])

    # Use actual image dimensions from meta to preserve aspect ratio
    img_w = meta.get("width", 1)
    img_h = meta.get("height", 1)
    svg_height = int(svg_width * img_h / img_w)

    paths = []
    for stroke in strokes:
        path = stroke.get("path", [])
        if not path:
            continue
        coords = []
        for point in path:
            x = point[0] * svg_width
            y = point[1] * svg_height
            coords.append(f"{x:.2f},{y:.2f}")
        d = "M " + " L ".join(coords)
        paths.append(f'  <path d="{d}" fill="none" stroke="black" stroke-width="1" stroke-linecap="round" stroke-linejoin="round"/>')

    svg_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{svg_width}" height="{svg_height}" viewBox="0 0 {svg_width} {svg_height}">
  <rect width="100%" height="100%" fill="white"/>
{chr(10).join(paths)}
</svg>"""

    with open(output_file, "w") as f:
        f.write(svg_content)
    print(f"Saved {len(paths)} strokes to {output_file} ({svg_width}x{svg_height})")

if __name__ == "__main__":
    input_file  = sys.argv[1] if len(sys.argv) > 1 else "robot_strokes.json"
    output_file = sys.argv[2] if len(sys.argv) > 2 else "output.svg"
    strokes_to_svg(input_file, output_file)