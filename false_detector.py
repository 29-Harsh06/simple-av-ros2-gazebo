#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray
from cv_bridge import CvBridge
import cv2
import numpy as np
from ultralytics import YOLO

class FalseDetectionFilterNode(Node):
    def __init__(self):
        super().__init__('false_detection_filter_node')
        self.subscription = self.create_subscription(Image, '/front_camera', self.camera_callback, 1) 
        self.bridge = CvBridge()
        
        # Proper separate publishers: one for numeric data, one for native video stream
        self.raw_bbox_pub = self.create_publisher(Float32MultiArray, '/raw_detections', 1)
        self.img_pub = self.create_publisher(Image, '/perception_debug_image', 1)
        
        self.model = YOLO("/mnt/c/Users/Harsh Parasnis/Desktop/Fun_project/runs/detect/train-6/weights/best.pt")
        self.get_logger().info("Segment 1: High-Speed Parallel Video Relay Online.")

    def camera_callback(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception:
            return

        h_frame, w_frame, _ = frame.shape
        MASK_LINE_Y = int(h_frame * 0.98)  

        mask = np.ones((h_frame, w_frame), dtype=np.uint8) * 255
        cv2.rectangle(mask, (0, MASK_LINE_Y), (w_frame, h_frame), 0, -1)
        masked_frame = cv2.bitwise_and(frame, frame, mask=mask)

        results = self.model.predict(masked_frame, conf=0.15, verbose=False, device='cpu')
        
        # Stream the background image layout natively
        self.img_pub.publish(msg)

        # CRASH FIX: Explicitly unwrap results[0] for BOTH safety length conditions
        if len(results) == 0 or len(results[0].boxes) == 0:
            return

        out_array = []
        for box in results[0].boxes:  # FIX: Iterate explicitly through results[0]
            cls_id = float(box.cls.item())
            conf = float(box.conf.item())
            x1, y1, x2, y2 = box.xyxy.cpu().numpy().tolist()[0]
            if (x2 - x1) >= (w_frame * 0.8):
                continue
            out_array.extend([x1, y1, x2, y2, conf, cls_id])

        msg_out = Float32MultiArray()
        msg_out.data = out_array
        self.raw_bbox_pub.publish(msg_out)


def main(args=None):
    rclpy.init(args=args)
    node = FalseDetectionFilterNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
