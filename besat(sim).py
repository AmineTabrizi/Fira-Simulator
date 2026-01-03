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
            # cv2.imshow("frame",frame)


            # gray_scale
            gray_scale = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            # cv2.imshow("gray", gray_scale)


            # hsv frame
            hsv_scale = cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
            # cv2.imshow("hsv", hsv_scale)


            blur = cv2.GaussianBlur(gray_scale, (3,15), 0)
            cv2.imshow("Blur", blur)

            edge = cv2.Canny(blur, 100, 300)
            cv2.imshow("edge", edge)

            height , width = edge.shape
            
            polygon = np.array(
                [
                    [(100, height),
                    (width-100, height),
                    (width-100, height//2),
                    (100, height//2)]
                ]
                    
                )
        
            mask = np.zeros_like(edge)
            cv2.fillPoly(mask,polygon , 255 )
           
            roi = cv2.bitwise_and(edge , mask)

            cv2.imshow("roi", roi)

            lines = cv2.HoughLinesP(roi, 1, np.pi/180, 50, minLineLength=50, maxLineGap=150)
            
            
            left_lines = []
            
            
            if lines is not None:
                for line in lines:
                    for x1, y1, x2, y2 in line:
                        avg_x = (x1 + x2) // 2  # Average x-coordinate of the line
                        if avg_x < width // 2:  # Left side of the image
                            left_lines.append((x1, y1, x2, y2))
                            
                        
                    
            
                    for line in left_lines:
                        cv2.line(frame, (line[0], line[1]), (line[2], line[3]), (0, 255, 0), 3)
            




            

            plt.imshow(hsv_scale) 
            plt.show()
            white_mask = cv2.inRange(hsv_scale,(29,100,240),(31,195,255))
            cv2.imshow("white_mask",white_mask)

            lines = cv2.HoughLinesP(white_mask, 1, np.pi/180, 50, minLineLength=50,maxLineGap=150)
            if lines is not None:
                sum_x = 0
                total = 0
                for line in lines:
                    x1, y1 , x2, y2 = line[0]
                    avg_x = (x1 + x2) // 2
                    print(f"avg: {avg_x}")
                    sum_x += avg_x
                    # total = total + 1
                    total += 1

                    cv2.line(frame ,(x1, y1), (x2, y2), (0, 255, 0), 3)

                if total > 0:
                    sum_x //= total
                    image_center = frame.shape[1] // 2
                    error = image_center - sum_x

                    Kp = 0.005  # ضریب کنترل — بعداً میتونی تنظیمش کنی
                    steering = Kp * error
                    

                    car.setSteering(steering)
                    
            else:
                print("No Line Detected!")






            
            

            # controll part
            car.setSpeed(30)
            
            


            cv2.imshow("Detected Lane", frame)

















            if cv2.waitKey(10) == ord('q'):
                break

            time.sleep(0.001)



























finally:
    timer = time.time()-orgin_time
    min = timer//60
    sec = timer- (min*60)

    print(f"{min} minutes and { sec}  seconds")
    car.stop()