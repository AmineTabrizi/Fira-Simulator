import avisengine
import config
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt
# from  ultralytics import YOLO
# import threading
# import tkinter as tk
# import time



#important functions

def stop_car(car):
    car.setSteering(0)
    while car.getSpeed():
        car.setSpeed(-150)
        car.getData()
    car.setSpeed(0)
    return True


def turn_the_car(car,s,t):
    time_ref = time.time()
    while((time.time()-time_ref)<t):
        car.getData()
        car.setSteering(s)
        car.setSpeed(25)



def turning_the_car(car,s,t):
    time_ref = time.time()
    while((time.time()-time_ref)<t):
        car.getData()
        car.setSteering(s)
        car.setSpeed(50)















# Connecting to the server (Simulator)
car = avisengine.Car()
car.connect(config.SIMULATOR_IP, config.SIMULATOR_PORT)





# Counter variable
counter = 0

debug_mode = False



time.sleep(3)
orgin_time = time.time()

try:
 
    while(True):
        # Counting the loops
        counter = counter + 1
        car.getData()
        if(counter >4):
            # orginal image
            frame = car.getImage()
            cv2.imshow("frame",frame)
            frame_copy = frame.copy()
            h,w,_ = frame_copy.shape
            mid = w//2
            base = mid+250


            # gray_scale
            gray_scale = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            cv2.imshow("gray", gray_scale)


            # hsv frame
            hsv_scale = cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
            cv2.imshow("hsv", hsv_scale)




            # image processing

            # plt.imshow(hsv_scale) 
            # plt.show()
            
            white_mask = cv2.inRange(hsv_scale,(29,100,240),(31,195,255))
            target = 300
            row = white_mask[target,:]
            row_wite = row == 255
            white_index_Right = np.where(row_wite)[0]
            r_r_p = 0
            if white_index_Right.size > 0:
                r_r_p = np.max(white_index_Right)
                # base = mid+190
                # if(r_r_p< mid):
                #     r_r_p = 0
                #     l_l_p = np.min(white_index_Right)
                #     base = mid-20
                #     cv2.circle(frame_copy,(l_l_p,target),5,(255,0,255),cv2.FILLED)
                cv2.circle(frame_copy,(r_r_p,target),5,(0,0,255),cv2.FILLED)

            # cv2.line(frame_copy,(mid,0),(mid,h),(0,0,255),2)
            print(r_r_p)
            cv2.imshow("white_mask",white_mask)
            cv2.imshow("white_mask_copy",frame_copy)


            # controll part
            car.setSpeed(0)
            car.setSteering(0)



























            if cv2.waitKey(10) == ord('q'):
                break

            time.sleep(0.001)



























finally:
    timer = time.time()-orgin_time
    min = timer//60
    sec = timer- (min*60)

    print(f"{min} minutes and { sec}  seconds")
    car.stop()