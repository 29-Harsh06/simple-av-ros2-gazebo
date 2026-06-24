#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
import numpy as np

class GoodConeFilterNode(Node):
    def __init__(self):
        super().__init__('good_cone_filter_node')
        self.subscription = self.create_subscription(Float32MultiArray, '/raw_detections', self.detections_callback, 1)
        self.verified_cone_pub = self.create_publisher(Float32MultiArray, '/verified_cones', 1)
        self.W_FRAME = 640.0
        self.H_FRAME = 480.0
        self.get_logger().info("Segment 2: Geometry Filter Online.")

    def depth_projection_m(self, u, v):
        focal_px = 554.0  
        cam_h_m = 0.55   
        pitch_rad = 0.15   
        y_pixel = v - (self.H_FRAME / 2)
        denom = y_pixel * np.cos(pitch_rad) + focal_px * np.sin(pitch_rad)
        if abs(denom) < 1e-3: return 0.0, 0.0
        x_m = (cam_h_m * (focal_px * np.cos(pitch_rad) - y_pixel * np.sin(pitch_rad))) / denom
        y_m = -((u - (self.W_FRAME / 2)) * x_m) / focal_px
        return x_m, y_m

    def detections_callback(self, msg):
        raw_data = msg.data
        if len(raw_data) == 0 or len(raw_data) % 6 != 0: return

        verified_packet = []
        for i in range(0, len(raw_data), 6):
            x1, y1, x2, y2, conf, color_code = raw_data[i:i+6]
            width = x2 - x1
            height = y2 - y1
            if height / float(width) < 1.1 or width < 6: continue

            x_meters, y_meters = self.depth_projection_m((x1+x2)/2, (y1+y2)/2)
            if 0.3 < x_meters < 12.0:
                verified_packet.extend([float(x_meters), float(y_meters), float(color_code)])

        msg_out = Float32MultiArray()
        msg_out.data = verified_packet
        self.verified_cone_pub.publish(msg_out)

def main(args=None):
    rclpy.init(args=args)
    node = GoodConeFilterNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
