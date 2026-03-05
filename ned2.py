from pyniryo import NiryoRobot
import json
import math
from tqdm import tqdm

# --- Configuration ---
ROBOT_IP = "your_robot_ip"
# robot = NiryoRobot(ROBOT_IP)
# robot.calibrate_auto()

# --- Z-Axis & Compensation Configuration ---
Z_IDEAL    = 0.1245  # Theoretical Z height at the base center (R=0)
Z_TRAVEL   = 0.1500  # Safe Z height when moving between strokes (lifted)

# Set K_FACTOR to 0.0 if you ever want to rely ONLY on the physical spring
K_FACTOR   = 0.0451  

ROLL       = 0.0
PITCH      = math.pi / 2   # 90° — pen perpendicular to ground
YAW        = 0.0

# --- Maximum Allowed Physical Workspace (Meters) ---
MAX_X_MIN, MAX_X_MAX = 0.20, 0.35  # 15cm max length
MAX_Y_MIN, MAX_Y_MAX = -0.10, 0.10 # 20cm max width


def calculate_proportional_bounds(meta_width, meta_height):
    """
    Calculates the actual X and Y boundaries to preserve the image's 
    aspect ratio within the maximum allowed physical workspace.
    """
    max_span_x = MAX_X_MAX - MAX_X_MIN
    max_span_y = MAX_Y_MAX - MAX_Y_MIN
    
    # Handle edge cases where metadata might be missing or zero
    if meta_height == 0: 
        meta_height = 1
        
    img_aspect = meta_width / meta_height
    
    # Try fitting to the max X span first
    test_span_x = max_span_x
    test_span_y = max_span_x / img_aspect
    
    if test_span_y <= max_span_y:
        # X is the limiting factor
        final_span_x = test_span_x
        final_span_y = test_span_y
    else:
        # Y is the limiting factor
        final_span_y = max_span_y
        final_span_x = max_span_y * img_aspect

    # Center the drawing perfectly inside the physical bounding box
    x_min = MAX_X_MIN + (max_span_x - final_span_x) / 2
    x_max = x_min + final_span_x
    y_min = MAX_Y_MIN + (max_span_y - final_span_y) / 2
    y_max = y_min + final_span_y
    
    return x_min, x_max, y_min, y_max

def map_coord(nx, ny, bounds):
    """Map normalized (0-1) coords to the newly calculated physical bounds."""
    x_min, x_max, y_min, y_max = bounds
    x = x_min + nx * (x_max - x_min)
    # Flip Y axis: normalized Y=0 is top, robot Y increases left
    y = y_min + (1.0 - ny) * (y_max - y_min)
    return x, y

def move_pose_compensated(robot_client, x, y, z_target, roll, pitch, yaw, k_factor=K_FACTOR):
    """
    Applies the software Z-compensation based on the radial distance 
    before sending the command to the robot.
    """
    radius = math.sqrt(x**2 + y**2)
    z_corrected = z_target - (radius * k_factor)
    
    robot_client.move_pose(x, y, z_corrected, roll, pitch, yaw, linear=True)

def main():
    # Load strokes
    with open("strokes.json", "r") as f:
        data = json.load(f)

    # Extract metadata for aspect ratio (defaulting to 1:1 if missing)
    meta = data.get("meta", {})
    img_width = meta.get("width", 1)
    img_height = meta.get("height", 1)
    
    # Calculate physical bounding box
    bounds = calculate_proportional_bounds(img_width, img_height)
    print(f"Canvas Bounds -> X: {bounds[0]:.3f} to {bounds[1]:.3f} | Y: {bounds[2]:.3f} to {bounds[3]:.3f}")

    strokes = data.get("strokes", [])

    for stroke in tqdm(strokes, desc="Drawing Progress", unit="stroke"):
        path = stroke.get("path", [])
        if not path:
            continue

        # 1. Move to start of stroke with pen lifted
        x0, y0 = map_coord(path[0][0], path[0][1], bounds)
        move_pose_compensated(robot, x0, y0, Z_TRAVEL, ROLL, PITCH, YAW)

        # 2. Lower pen to paper
        move_pose_compensated(robot, x0, y0, Z_IDEAL, ROLL, PITCH, YAW)

        # 3. Draw the stroke
        for point in path[1:]:
            x, y = map_coord(point[0], point[1], bounds)
            move_pose_compensated(robot, x, y, Z_IDEAL, ROLL, PITCH, YAW)

        # 4. Lift pen after stroke
        x_last, y_last = map_coord(path[-1][0], path[-1][1], bounds)
        move_pose_compensated(robot, x_last, y_last, Z_TRAVEL, ROLL, PITCH, YAW)

    # robot.go_to_sleep()
    # robot.close_connection()

if __name__ == "__main__":
    main()