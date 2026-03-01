import logging

import matplotlib.pyplot as plt
import numpy as np
import pyrealsense2 as rs
import cv2
logger = logging.getLogger(__name__)


class RealSenseCamera:
    def __init__(self,device_id,width=640,height=480,fps=30):
        self.device_id = device_id
        self.width = width
        self.height = height
        self.fps = fps

    def connect(self):
        # Start and configure
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(str(self.device_id))
        config.enable_stream(rs.stream.color, self.width, self.height, rs.format.rgb8, self.fps)
        self.pipeline.start(config)

    def get_image(self):
        frames = self.pipeline.wait_for_frames()
        color_image = frames.get_color_frame()
        color_image = np.asanyarray(color_image.get_data())

        return color_image
            
    def show_image(self,window_name='RealSense'):
        images = self.get_image()
        images = cv2.cvtColor(images, cv2.COLOR_RGB2BGR)
        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        cv2.imshow(window_name, images)
        key = cv2.waitKey(1)
          

if __name__ == '__main__':
    cam_top = RealSenseCamera(device_id='129122070188',width=640,height=480,fps=30)   # D435i
    cam_right = RealSenseCamera(device_id='035422071615',width=640,height=480,fps=30) # D405
    cam_top.connect()
    cam_right.connect()
    while True:
        cam_top.show_image(window_name='RealSense Top')
        cam_right.show_image(window_name='RealSense Right')
