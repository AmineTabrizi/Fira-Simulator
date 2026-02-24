import avisengine
import config
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO




def detect_april_tag(image):
    center_y =0
    center_x = 0
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    
    parameters = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)
    corners, ids, _ = detector.detectMarkers(gray_image)
    
    
    if ids is not None:
        for i in range(len(ids)):
            myTagId=ids[i][0]
            #2: right / 3: left / 1,4: straight / 5: stop
            if myTagId==1:
                myTagDirectionText= "Straight"
            elif myTagId==0: myTagDirectionText="Right"
            elif myTagId==2: myTagDirectionText="Left"
            elif myTagId==5: myTagDirectionText="STOP"

            # print(f"Tag ID: {myTagId}")
            cv2.putText(image, f'Tag ID: {myTagDirectionText}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

            corner_points = corners[i][0]
            center_x = int(np.mean(corner_points[:, 0]))
            center_y = int(np.mean(corner_points[:, 1]))
            #cv2.polylines(image, [np.int32(corners[i])], True, (0, 255, 0), 2)
    else: 
        #cv2.imshow("Image", image)
        return -100 , 0, 0
    center_x ,center_y
    height, width = image.shape[:2]
    car_position = (width // 2, height - 117)
    DistanceApril = int(np.sqrt((center_x - car_position[0]) ** 2 + (center_y - car_position[1]) ** 2))

    return myTagId , DistanceApril, center_x















def white_lines_Distance(image, greenLineStart, greenLineEnd, blueLineYDistance):
    """
    Detects the distance of white lines in the image from the car's current position.
    
    Args:
        image (numpy.ndarray): The input image on which line detection will be performed.
        
    Returns:
        tuple: Contains the processed image with annotated lines and circles,
               distance to the front line (disfront), 
               distance to the left line (disleft),
               distance to the right line (disright),
               midline status ("continuous" or "discontinuous"),
               side of the line where the car is ("Left" or "Right").
    """    
    height, width = image.shape[:2]
    car_position = (width // 2, height - 117)
    
    # Edge detection using Canny
    gray = cv2.cvtColor(image , cv2.COLOR_RGB2GRAY)
    gaussian = cv2.GaussianBlur(gray,(5,5),0)
    edges = cv2.Canny(gaussian,50,150,apertureSize=3)
    
    # Line detection using Hough Transform
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 100, minLineLength=50, maxLineGap=10)
    
    # Define reference lines (blue and green)
    blue_line = np.array([[(5 , car_position[1] - blueLineYDistance), (width - 5, car_position[1] - blueLineYDistance)]], dtype=np.int32)
    green_line = np.array([[(car_position[0], car_position[1] - greenLineStart), (car_position[0], car_position[1] - greenLineEnd)]], dtype=np.int32)
    red_line = np.array([[(car_position[0]+10, car_position[1] - greenLineStart), (car_position[0]+10, car_position[1] - greenLineEnd-50)]], dtype=np.int32)
    #blue_line2 = np.concatenate([blue_line-20, blue_line+20], axis=0)
    
    # Draw reference lines on the image
    #cv2.polylines(image, blue_line, isClosed=True, color=(255, 0, 0), thickness=2)
    #cv2.polylines(image, red_line, isClosed=True, color=(0, 0, 255), thickness=2)
    #cv2.polylines(image, green_line, isClosed=True, color=(0, 225, 255), thickness=2)

    # Initialize lists for detected lines
    left_lines = []
    right_lines = []
    horizontal_lines = []

    # Classify detected lines based on their slope
    for line in lines:
        x1, y1, x2, y2 = line[0]
        slope = (y2 - y1) / (x2 - x1)
        angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi 
        
        if abs(angle) < 10:
            horizontal_lines.append(line)
        elif slope < 0:
            left_lines.append(line)
        else:
            right_lines.append(line)
    
    # Sort lines by their y-intercept
    left_lines = sorted(left_lines, key=lambda line: line[0][1])
    right_lines = sorted(right_lines, key=lambda line: line[0][1])

    # Find intersections with the green line
    front_points = []
    for line in horizontal_lines:
        x1, y1, x2, y2 = line[0]
        x3, y3 = green_line[0][0]
        x4, y4 = green_line[0][1]
        
        # Calculate intersection point using line equations
        denominator = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if denominator == 0:
            continue
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denominator
        u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denominator
        
        if 0 <= t <= 1 and 0 <= u <= 1:
            x = int(x1 + t * (x2 - x1))
            y = int(y1 + t * (y2 - y1))
            front_points.append(y)
    
    front_points2 = []
    for line in horizontal_lines:
        x1, y1, x2, y2 = line[0]
        x3, y3 = red_line[0][0]
        x4, y4 = red_line[0][1]
        
        # Calculate intersection point using line equations
        denominator = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if denominator == 0:
            continue
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denominator
        u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denominator
        
        if 0 <= t <= 1 and 0 <= u <= 1:
            x = int(x1 + t * (x2 - x1))
            y = int(y1 + t * (y2 - y1))
            front_points2.append(y)
            

    # Calculate distance to the front line
    if front_points:
        disfront = abs(min(front_points) - car_position[1]) - 10
       # cv2.circle(image, (frontx, min(front_points)), 5, (0, 0, 255), -1)  # Draw red circle
    else:
        disfront = float('inf')


    # Calculate distance to the front line
    if front_points2:
        disfront2 = abs(min(front_points2) - car_position[1]) - 10
       # cv2.circle(image, (frontx, min(front_points)), 5, (0, 0, 255), -1)  # Draw red circle
    else:
        disfront2 = float('inf')


    # Find intersections with the blue line
    intersection_points = []
    right_pointsX = []
    right_pointsY = []
    left_pointsX = []
    left_pointsY = []
    
    for side_lines in [left_lines, right_lines]:
        for line in side_lines:
            x1, y1, x2, y2 = line[0]
            x3, y3 = blue_line[0][0]
            x4, y4 = blue_line[0][1]
            
            # Calculate intersection point using line equations
            denominator = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
            if denominator == 0:
                continue
            t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denominator
            u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denominator
            
            if 0 <= t <= 1 and 0 <= u <= 1:
                x = int(x1 + t * (x2 - x1))
                y = int(y1 + t * (y2 - y1))
                intersection_points.append((x, y))
                
                # Classify intersection points based on car position
                if car_position[0] - x < 0:
                    right_pointsX.append(x)
                    right_pointsY.append(y)
                   # cv2.circle(image, (x, y), 5, (255, 0, 0), -1)  # Draw blue circle
                else:
                    left_pointsX.append(x)
                    left_pointsY.append(y)
                    #cv2.circle(image, (x, y), 5, (255, 0, 0), -1)  # Draw blue circle

    # Determine the status of the midline and the side of the line where the car is
   
    
    disright = 0
    disleft = 0
    
    if right_pointsX:
        disright = abs(min(right_pointsX) - car_position[0])
       # cv2.circle(image, (min(right_pointsX), min(right_pointsY)), 5, (255, 0, 255), -1)  
 
    if left_pointsX:
        disleft = abs(max(left_pointsX) - car_position[0])
       # cv2.circle(image, (max(left_pointsX), max(left_pointsY)), 5, (255, 255, 0), -1) 
  
    return  disfront, disleft, disright,right_lines, horizontal_lines,left_lines,disfront2














def detect_side(side_mask):
    side_pix = np.mean(np.where(side_mask[150:190, :]>0), axis=1)[1]
    return side_pix



def region_of_interest(image):
    (height, width) = image.shape
    mask = np.zeros_like(image)
    polygon = np.array([[
        (0, height),
        (0, 180),
        (80, 130),
        (176,130),
        (width, 180),   
        (width, height),
    ]], np.int32)

    cv2.fillPoly(mask, polygon, 255)
    masked_image = cv2.bitwise_and(image,image,mask=mask)
 
    return masked_image



def detect_lines(image):
        
    rho = 1  
    angle = np.pi / 180  
    min_threshold = 10  
    lines = cv2.HoughLinesP(image, rho, angle, min_threshold, np.array([]), minLineLength=8, maxLineGap=4)
                
    return lines


def find_lines(frame, lines):
    a = np.zeros_like(frame)
    try:
        left_line_x = []
        left_line_y = []
        right_line_x = []
        right_line_y = []
        for line in lines:
            for x1, y1, x2, y2 in line:
                slope = (y2 - y1) / (x2 - x1) 
                if abs(slope) < 0.5: 
                    continue
                if slope <= 0:
                    left_line_x.extend([x1, x2])
                    left_line_y.extend([y1, y2])
                else: 
                    right_line_x.extend([x1, x2])
                    right_line_y.extend([y1, y2])
        min_y = int(frame.shape[0] * (3 / 5)) 
        max_y = int(frame.shape[0]) 
        poly_left = np.poly1d(np.polyfit(left_line_y, left_line_x, deg=1))
        left_x_start = int(poly_left(max_y))
        left_x_end = int(poly_left(min_y))
        poly_right = np.poly1d(np.polyfit( right_line_y, right_line_x, deg=1))
        right_x_start = int(poly_right(max_y))
        right_x_end = int(poly_right(min_y))
        cv2.line(a, (left_x_start, max_y), (left_x_end, min_y), [255,0,0], 5)
        cv2.line(a, (right_x_start, max_y), (right_x_end, min_y), [255,0,0], 5)
        present_pix = (left_x_end+right_x_end)/2
    except:
        present_pix = 123
    return a, present_pix



def stop_car(car):
    car.setSteering(0)
    while car.getSpeed():
        car.setSpeed(-150)
        car.getData()
    car.setSpeed(0)
    return True


def turn_the_car(car,s,t,speed):
    time_ref = time.time()
    while((time.time()-time_ref)<t):
        car.getData()
        car.setSteering(s)
        car.setSpeed(speed)



def turning_the_car(car,s,t):
    time_ref = time.time()
    while((time.time()-time_ref)<t):
        car.getData()
        car.setSteering(s)
        car.setSpeed(50)




car = avisengine.Car()
car.connect(config.SIMULATOR_IP, config.SIMULATOR_PORT)

roadstatus = 1
stopping = 130
blueLineYDistance = 90
sign = 1


threshold = 0.0
model = YOLO("C:/Users/NIKAN/Desktop/Projects/Avis/Simulator/City/best.pt")

# Counter variable
counter = 0

debug_mode = False

TurnLeft = 0


time.sleep(3)
orgin_time = time.time()

try:
 
    while(True):
        # Counting the loops
        counter = counter + 1
        car.getData()
        if(counter >5):
            # orginal image
            mainclassid = None
            frame = car.getImage()
            frame_copy = frame.copy()
            results = model(frame)[0]
            for result in results.boxes.data.tolist():
                x1, y1, x2, y2, score, class_id = result
                mainclassid = class_id
                
                if score >= threshold:
                    # print(x1)
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 4)
                    cv2.putText(frame, results.names[int(class_id)].upper(), (int(x1), int(y1 - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 3, cv2.LINE_AA)
            # cv2.imshow('frame_1', frame_copy)

            

            



            
            carSpeed = car.getSpeed()
            
            cv2.imshow("frame",frame)
        
            dFront,Dleft,Dright, right_lines, horizontal_lines, left_lines,dFront2 =white_lines_Distance(frame_copy, 15, stopping, blueLineYDistance)

            car.setSpeed(0)
            frame = cv2.resize(frame,(256,256))
            gray_scale = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            hsv_frame = cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
            white_mask = cv2.inRange(frame, np.array([240,240,240]), np.array([255,255,255]))
            # cv2.imshow("white_mask",white_mask)
            lines = detect_lines(region_of_interest(white_mask))
            side_line_mask,present_pxl = find_lines(white_mask, lines)
            # cv2.imshow("side_line",side_line_mask)
            # print(present_pxl)
            side_pixl = detect_side(white_mask)
            # cv2.imshow("framecopy",frame_copy)
            # print(dFront)
           





            
                        
                        
                
                

            
            # if sign == 4 or sign == 6:  
            #     if dFront!=float("inf"):
            #         if Dleft != float("inf"): # stop car (Left no sign)
            #             # Turn Left
            #             turn_the_car(car,-180,1.6,25)
                        
            #             roadstatus = 1
            #             sign += 1
                    
            # tag,DistanceApril, center_x = detect_april_tag(frame)
            # print(tag)


            # if tag != -100:
            # def check_tag():
                
                
                        
            


            
            
            
            if roadstatus == 1: 
                error = present_pxl - 130
                car.setSteering(error)
                car.setSpeed(30)
                # if dFront2 != float("inf"):  
                #     if carSpeed > 35:
                #         car.setSpeed(-35)
                # else:
                #     car.setSpeed(42)   

                if dFront != float("inf"):
                    print("Close to stop line")
                    
                    roadstatus = 2
                
                elif mainclassid == None:
                    if dFront != float("inf"):
                        if Dleft != float("inf"):
                            turn_the_car(car,-150,1.7,20)
                            roadstatus = 1
                # if tag == 5:
                #     print('STOP!!!!')
                #     car.stop(car)
                #     break



            if roadstatus ==2:  # stop car
                
                command = stop_car(car)
                
                #april tag
                # tag,DistanceApril, center_x = detect_april_tag(frame)
                # print(tag)
                # cv2.putText(frame, f'tag: {tag}', (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                
                
                #stop

                time.sleep(3)
                
                if mainclassid == 0:
                    roadstatus=3
                if mainclassid == 1:
                    roadstatus=4
                if mainclassid == 2:
                    roadstatus=5
                if mainclassid == 3:
                    roadstatus=6
                
                
                
            
            
                
            
                            
                        
            

            if roadstatus == 3 :       #turn right
                
                turn_the_car(car,70,2.6,30)
                roadstatus = 1






            if roadstatus == 4 :      #turn left
                # if sign == 8:
                #     print("Left(8)")
                #     turn_the_car(car,0,1.3,37)
                #     turn_the_car(car,-80,1.3,37)
                # else:
                    turn_the_car(car,0,1.4,37)
                    turn_the_car(car,-80,1.3,37)
                
                    roadstatus = 1




            if roadstatus == 5 :       #straight
                reftime = time.time()

                error = Dright - 147
                car.setSteering(error)
                car.setSpeed(20)
                if time.time() - reftime < 4.5:
                    print("!!")
                    roadstatus = 1
                
                
                
                





            if roadstatus == 6 :         #stop 
                break
        
            
                            
                        
            



                


            


           


            if cv2.waitKey(10) == ord('q'):
                break

            time.sleep(0.001)
finally:
    timer = time.time()-orgin_time
    min = timer//60
    sec = timer- (min*60)

    print(f"{min} minutes and { sec}  seconds")
    car.stop()
            


