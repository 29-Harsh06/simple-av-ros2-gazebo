#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray
from geometry_msgs.msg import Twist  
from cv_bridge import CvBridge
import cv2
import numpy as np

class PathPlannerDecisionNode(Node):
    def __init__(self):
        super().__init__('path_planner_decision_node')
        self.bridge = CvBridge()
        
        # Reduced queue size to 1 to force ROS 2 to drop laggy background images instantly
        self.cone_sub = self.create_subscription(Float32MultiArray, '/verified_cones', self.cones_callback, 1)
        self.image_sub = self.create_subscription(Image, '/perception_debug_image', self.image_callback, 1)
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 1)
        
        self.W_FRAME = 640
        self.H_FRAME = 480
        self.car_x = self.W_FRAME // 2
        self.MASK_LINE_Y = int(self.H_FRAME * 0.85)
        
        self.latest_frame = None
        self.prev_pts_x = None
        self.prev_pts_y = None
        self.ALPHA = 0.30  
        self.get_logger().info("Segment 3: Straight Calibration Node Active.")

    def image_callback(self, msg):
        try:
            self.latest_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception:
            return

    def meters_to_pixels(self, x_m, y_m):
        focal_px = 554.0  
        cam_h_m = 0.55   
        pitch_rad = 0.15   
        cx = self.W_FRAME / 2
        cy = self.H_FRAME / 2
        if x_m <= 0.1: return int(cx), int(self.MASK_LINE_Y)
        denom = x_m * np.cos(pitch_rad) + cam_h_m * np.sin(pitch_rad)
        if abs(denom) < 1e-3: return int(cx), int(cy)
        y_pixel = (cam_h_m * focal_px * np.cos(pitch_rad) - x_m * focal_px * np.sin(pitch_rad)) / denom
        v = int(y_pixel + cy)
        u = int(cx - (y_m * focal_px) / x_m)
        return np.clip(u, 0, self.W_FRAME), np.clip(v, 0, self.H_FRAME)

    def cones_callback(self, msg):
        raw_packet = msg.data
        if len(raw_packet) % 3 != 0: return

        # Read live background image frame or fallback to a black mat screen
        if self.latest_frame is not None:
            frame = self.latest_frame.copy()
        else:
            frame = np.zeros((self.H_FRAME, self.W_FRAME, 3), dtype=np.uint8)
        
        blue_meters = []
        yellow_meters = []

        for i in range(0, len(raw_packet), 3):
            x_m = raw_packet[i]
            y_m = raw_packet[i+1]
            color_code = int(raw_packet[i+2])

            u, v = self.meters_to_pixels(x_m, y_m)
            color = (255, 0, 0) if color_code == 0 else (0, 255, 255)
            cv2.circle(frame, (u, v), 6, color, -1)

            if color_code == 0: blue_meters.append(np.array([x_m, y_m]))
            else: yellow_meters.append(np.array([x_m, y_m]))

        metric_path_points = []
        if len(blue_meters) > 0 and len(yellow_meters) > 0:
            for b_c in blue_meters:
                closest_y = min(yellow_meters, key=lambda y: np.linalg.norm(b_c - y))
                if np.linalg.norm(b_c - closest_y) < 2.0:
                    metric_path_points.append((b_c + closest_y) / 2.0)

        if len(metric_path_points) < 1:
            if len(yellow_meters) > 0:
                for y_m in yellow_meters: metric_path_points.append(y_m + np.array([0.0, -1.5]))
            elif len(blue_meters) > 0:
                for b_m in blue_meters: metric_path_points.append(b_m + np.array([0.0, 1.5]))

        metric_path_points.sort(key=lambda p: p[0]) 
        final_metric_anchors = [np.array([0.0, 0.0])] + metric_path_points
        twist = Twist()

        if len(final_metric_anchors) >= 2:
            pts = np.array(final_metric_anchors)
            X_m = pts[:, 0]
            Y_m = pts[:, 1]

            degree = 2 if len(final_metric_anchors) >= 3 else 1
            poly_curve = np.polyfit(X_m, Y_m, degree)

            eval_x_m = np.linspace(0.0, max(8.0, max(X_m)), 30)
            eval_y_m = np.polyval(poly_curve, eval_x_m)

            pixel_curve_pts = []
            for mx, my in zip(eval_x_m, eval_y_m):
                u, v = self.meters_to_pixels(mx, my)
                pixel_curve_pts.append([u, v])

            pts_array = np.array(pixel_curve_pts, dtype=np.int32)
            x_calculated = pts_array[:, 0]
            y_calculated = pts_array[:, 1]

            if self.prev_pts_x is not None and len(x_calculated) == len(self.prev_pts_x):
                x_calculated = self.ALPHA * x_calculated + (1 - self.ALPHA) * self.prev_pts_x
                y_calculated = self.ALPHA * y_calculated + (1 - self.ALPHA) * self.prev_pts_y
            self.prev_pts_x, self.prev_pts_y = x_calculated, y_calculated

            curve_render_pts = np.column_stack((x_calculated, y_calculated)).astype(np.int32)

            # --- PURE PURSUIT LATERAL TUNING ---
            lookahead_idx = 12  
            target_x = x_calculated[lookahead_idx]
            
            # Error = Target Point Pixel minus Center Camera Pixel Axis
            error_x = target_x - self.car_x
            
            # STEERING SIGN DIRECTION: Changed to a negative coefficient matrix wrapper 
            # If line shifts right (error > 0), angular velocity MUST turn right (negative clockwise twist)
            steering_gain = -0.0035  
            angular_z_cmd = float(error_x * steering_gain)

            twist.linear.x = 2.0  # Cruise forward 
            twist.angular.z = np.clip(angular_z_cmd, -0.4, 0.4)

           # cv2.polylines(frame, [curve_render_pts], isClosed=False, color=(0, 255, 0), thickness=4, lineType=cv2.LINE_AA)
            cv2.circle(frame, (int(target_x), int(y_calculated[lookahead_idx])), 8, (255, 0, 255), -1)
        else:
            twist.linear.x = 0.1
            twist.angular.z = 0.0

        self.cmd_vel_pub.publish(twist)
        cv2.line(frame, (0, self.MASK_LINE_Y), (self.W_FRAME, self.MASK_LINE_Y), (0, 0, 255), 2)
        cv2.imshow("Formula Student Modular Path Planner", frame)
        cv2.waitKey(1)

def main(args=None):
    rclpy.init(args=args)
    node = PathPlannerDecisionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
