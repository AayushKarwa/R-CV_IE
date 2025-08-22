import cv2
import numpy as np
import matplotlib.pyplot as plt
import random
from collections import namedtuple
from scipy.spatial import distance
import math

# -----------------------
# Enhanced Depth Processing
# -----------------------
def load_and_process_depth(image_path):
    """Load and preprocess depth/disparity image"""
    depth_img = cv2.imread("disp6.png", cv2.IMREAD_GRAYSCALE)
    if depth_img is None:
        raise FileNotFoundError(f"❌ Could not load image: {image_path}")
    
    # Apply Gaussian blur to reduce noise
    depth_smooth = cv2.GaussianBlur(depth_img, (5, 5), 1.0)
    
    # Normalize to full range
    depth_norm = cv2.normalize(depth_smooth, None, 0, 255, cv2.NORM_MINMAX)
    
    return depth_img, depth_norm

# -----------------------
# Improved Occupancy Grid Creation
# -----------------------
def create_occupancy_grid(depth_img, grid_size=(50, 50), obstacle_threshold=100, invert_depth=False):
    """Create occupancy grid from depth image with better obstacle detection"""
    
    # Resize depth image to grid size
    depth_resized = cv2.resize(depth_img, grid_size, interpolation=cv2.INTER_AREA)
    
    # Analyze depth distribution to determine threshold logic
    mean_val = np.mean(depth_resized)
    print(f"🔍 Depth analysis - Mean: {mean_val:.1f}, Threshold: {obstacle_threshold}")
    
    # Create binary occupancy grid
    if invert_depth or mean_val > 127:  # If image is mostly bright, invert logic
        # Higher depth values (farther/background) are obstacles
        occupancy = (depth_resized > obstacle_threshold).astype(np.uint8)
        print("📊 Using inverted threshold (bright = obstacle)")
    else:
        # Lower depth values (closer objects) are obstacles
        occupancy = (depth_resized < obstacle_threshold).astype(np.uint8)
        print("📊 Using normal threshold (dark = obstacle)")
    
    # Apply morphological operations to clean up the grid
    kernel = np.ones((2, 2), np.uint8)
    occupancy = cv2.morphologyEx(occupancy, cv2.MORPH_OPEN, kernel)
    occupancy = cv2.morphologyEx(occupancy, cv2.MORPH_CLOSE, kernel)
    
    return occupancy

# -----------------------
# Smart Threshold Selection
# -----------------------
def find_optimal_threshold(depth_img, target_free_ratio=0.4):
    """Find optimal threshold for good free space ratio"""
    best_threshold = 100
    best_ratio = 0
    mean_depth = np.mean(depth_img)
    
    print(f"🔍 Analyzing depth image - Mean value: {mean_depth:.1f}")
    
    # Determine if we should invert the threshold logic
    invert_logic = mean_depth > 127
    
    for threshold in range(30, 200, 15):
        test_grid = create_occupancy_grid(depth_img, obstacle_threshold=threshold, invert_depth=invert_logic)
        free_ratio = np.mean(test_grid == 0)
        
        print(f"   Threshold {threshold}: Free ratio = {free_ratio:.2f}")
        
        if abs(free_ratio - target_free_ratio) < abs(best_ratio - target_free_ratio):
            best_ratio = free_ratio
            best_threshold = threshold
            
        # Accept if we have reasonable free space (between 25% and 70%)
        if 0.25 <= free_ratio <= 0.7 and free_ratio >= target_free_ratio * 0.8:
            best_threshold = threshold
            best_ratio = free_ratio
            break
    
    print(f"✅ Selected threshold: {best_threshold}, Free space ratio: {best_ratio:.2f}")
    return best_threshold, invert_logic

# -----------------------
# Enhanced RRT Implementation
# -----------------------
Node = namedtuple("Node", ["x", "y", "parent"])

class RRTPlanner:
    def __init__(self, grid, step_size=3, goal_bias=0.1):
        self.grid = grid
        self.height, self.width = grid.shape
        self.step_size = step_size
        self.goal_bias = goal_bias
        self.nodes = []
    
    def distance(self, n1, n2):
        return np.sqrt((n1.x - n2.x)**2 + (n1.y - n2.y)**2)
    
    def is_valid_point(self, x, y):
        """Check if point is within bounds and not an obstacle"""
        if not (0 <= x < self.width and 0 <= y < self.height):
            return False
        return self.grid[y, x] == 0
    
    def is_collision_free(self, n1, n2):
        """Check if path between two nodes is collision-free"""
        # Sample points along the line
        num_points = max(int(self.distance(n1, n2)), 5)
        x_points = np.linspace(n1.x, n2.x, num_points)
        y_points = np.linspace(n1.y, n2.y, num_points)
        
        for x, y in zip(x_points, y_points):
            x_int, y_int = int(round(x)), int(round(y))
            if not self.is_valid_point(x_int, y_int):
                return False
        return True
    
    def get_random_point(self, goal):
        """Get random point with goal bias"""
        if random.random() < self.goal_bias:
            return Node(goal[0], goal[1], None)
        else:
            return Node(random.randint(0, self.width-1), 
                       random.randint(0, self.height-1), None)
    
    def find_nearest_node(self, point):
        """Find nearest node to given point"""
        return min(self.nodes, key=lambda n: self.distance(n, point))
    
    def steer(self, from_node, to_point):
        """Steer from node towards point with step size limit"""
        dist = self.distance(from_node, to_point)
        if dist <= self.step_size:
            return Node(to_point.x, to_point.y, from_node)
        
        # Limit step size
        theta = math.atan2(to_point.y - from_node.y, to_point.x - from_node.x)
        new_x = int(from_node.x + self.step_size * math.cos(theta))
        new_y = int(from_node.y + self.step_size * math.sin(theta))
        
        return Node(new_x, new_y, from_node)
    
    def plan(self, start, goal, max_iterations=2000):
        """Main RRT planning algorithm"""
        print(f"🚀 Starting RRT from {start} to {goal}")
        
        # Initialize with start node
        self.nodes = [Node(start[0], start[1], None)]
        goal_node = Node(goal[0], goal[1], None)
        
        for iteration in range(max_iterations):
            # Sample random point
            rand_point = self.get_random_point(goal)
            
            # Find nearest node
            nearest = self.find_nearest_node(rand_point)
            
            # Steer towards random point
            new_node = self.steer(nearest, rand_point)
            
            # Check if new node is valid and collision-free
            if (self.is_valid_point(new_node.x, new_node.y) and 
                self.is_collision_free(nearest, new_node)):
                
                self.nodes.append(new_node)
                
                # Check if we reached the goal
                if self.distance(new_node, goal_node) <= self.step_size:
                    print(f"✅ Goal reached in {iteration+1} iterations!")
                    return self.extract_path(new_node)
                
                # Progress indicator
                if (iteration + 1) % 500 == 0:
                    print(f"🔄 Iteration {iteration+1}/{max_iterations}")
        
        print("❌ Max iterations reached without finding path")
        return None
    
    def extract_path(self, goal_node):
        """Extract path from goal to start"""
        path = []
        current = goal_node
        while current is not None:
            path.append((current.x, current.y))
            current = current.parent
        return path[::-1]

# -----------------------
# Safe Start/Goal Selection
# -----------------------
def find_safe_positions(grid):
    """Find safe start and goal positions"""
    free_cells = np.argwhere(grid == 0)
    if len(free_cells) < 2:
        raise ValueError("❌ Not enough free space in occupancy grid")
    
    # Select start and goal from corners if possible
    corners = [(0, 0), (0, grid.shape[0]-1), 
               (grid.shape[1]-1, 0), (grid.shape[1]-1, grid.shape[0]-1)]
    
    safe_corners = []
    for corner in corners:
        x, y = corner
        if 0 <= x < grid.shape[1] and 0 <= y < grid.shape[0] and grid[y, x] == 0:
            safe_corners.append((x, y))
    
    if len(safe_corners) >= 2:
        start = safe_corners[0]
        goal = safe_corners[-1]
    else:
        # Fallback to any free cells
        start = tuple(free_cells[0][::-1])  # Convert (y,x) to (x,y)
        goal = tuple(free_cells[-1][::-1])
    
    return start, goal

# -----------------------
# Enhanced Visualization
# -----------------------
def visualize_results(depth_orig, depth_processed, occupancy_grid, path, start, goal):
    """Create comprehensive visualization"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Original depth image
    axes[0,0].imshow(depth_orig, cmap='gray')
    axes[0,0].set_title('Original Depth/Disparity Map', fontsize=12, fontweight='bold')
    axes[0,0].axis('off')
    
    # Processed depth image
    axes[0,1].imshow(depth_processed, cmap='gray')
    axes[0,1].set_title('Processed Depth Map', fontsize=12, fontweight='bold')
    axes[0,1].axis('off')
    
    # Occupancy grid
    axes[1,0].imshow(occupancy_grid, cmap='gray_r')
    axes[1,0].set_title('Occupancy Grid\n(White=Free, Black=Obstacle)', fontsize=12, fontweight='bold')
    axes[1,0].axis('off')
    
    # RRT path visualization
    path_vis = np.zeros((occupancy_grid.shape[0], occupancy_grid.shape[1], 3))
    path_vis[:,:,0] = occupancy_grid  # Red channel for obstacles
    path_vis[:,:,1] = 1 - occupancy_grid  # Green channel for free space
    path_vis[:,:,2] = 1 - occupancy_grid  # Blue channel for free space
    
    if path:
        # Draw path
        for i, (x, y) in enumerate(path):
            if 0 <= x < path_vis.shape[1] and 0 <= y < path_vis.shape[0]:
                # Color path from blue (start) to red (goal)
                ratio = i / max(1, len(path) - 1)
                path_vis[y, x] = [1, 1-ratio, ratio]  # Gradient from yellow to red
        
        # Mark start and goal
        if start:
            sx, sy = start
            if 0 <= sx < path_vis.shape[1] and 0 <= sy < path_vis.shape[0]:
                path_vis[sy, sx] = [0, 1, 0]  # Green start
        
        if goal:
            gx, gy = goal
            if 0 <= gx < path_vis.shape[1] and 0 <= gy < path_vis.shape[0]:
                path_vis[gy, gx] = [1, 0, 0]  # Red goal
    
    axes[1,1].imshow(path_vis)
    axes[1,1].set_title(f'RRT Path Planning\n(Green=Start, Red=Goal, Path Length={len(path) if path else 0})', 
                       fontsize=12, fontweight='bold')
    axes[1,1].axis('off')
    
    plt.suptitle('Vision-Based Path Planning System using RRT and Stereo Depth Estimation', 
                 fontsize=16, fontweight='bold', y=0.95)
    plt.tight_layout()
    plt.show()

# -----------------------
# Main execution
# -----------------------
def main():
    try:
        # Load and process depth image
        print("📁 Loading depth image...")
        depth_original, depth_processed = load_and_process_depth("disp6.png")
        
        # Find optimal threshold
        print("🔍 Finding optimal threshold...")
        optimal_threshold, invert_depth = find_optimal_threshold(depth_processed)
        
        # Create occupancy grid
        print("🗺️ Creating occupancy grid...")
        occupancy_grid = create_occupancy_grid(depth_processed, 
                                             grid_size=(50, 50), 
                                             obstacle_threshold=optimal_threshold,
                                             invert_depth=invert_depth)
        
        # Find safe start and goal positions
        print("📍 Finding safe start and goal positions...")
        start, goal = find_safe_positions(occupancy_grid)
        print(f"Start: {start}, Goal: {goal}")
        
        # Plan path using RRT
        print("🛤️ Planning path using RRT...")
        planner = RRTPlanner(occupancy_grid, step_size=3, goal_bias=0.15)
        path = planner.plan(start, goal, max_iterations=2000)
        
        if path:
            print(f"✅ Path found! Length: {len(path)} points")
        else:
            print("❌ No path found, creating fallback straight-line path")
            # Create straight-line fallback
            x_points = np.linspace(start[0], goal[0], 20, dtype=int)
            y_points = np.linspace(start[1], goal[1], 20, dtype=int)
            path = list(zip(x_points, y_points))
        
        # Visualize results
        print("📊 Creating visualization...")
        visualize_results(depth_original, depth_processed, occupancy_grid, path, start, goal)
        
        # Print statistics
        print("\n📈 System Statistics:")
        print(f"   • Grid size: {occupancy_grid.shape}")
        print(f"   • Obstacle ratio: {np.mean(occupancy_grid == 1):.2f}")
        print(f"   • Free space ratio: {np.mean(occupancy_grid == 0):.2f}")
        print(f"   • Path length: {len(path)} points")
        print(f"   • Start position: {start}")
        print(f"   • Goal position: {goal}")
        
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()