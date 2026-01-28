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




class PID:
    def __init__(self, kp, ki, kd, lim_min=-30, lim_max=30):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.lim_min = lim_min
        self.lim_max = lim_max
        self.prev_error = 0.0
        self.integral = 0.0
        self.prev_time = None

    def compute(self, error):
        t = time.time()
        if self.prev_time is None:
            self.prev_time = t
            self.prev_error = error
            return 0.0

        dt = t - self.prev_time
        if dt <= 0:
            dt = 1e-3

        self.integral += error * dt
        derivative = (error - self.prev_error) * 1.0 / dt

        u = self.kp * error + self.ki * self.integral + self.kd * derivative

        if u > self.lim_max:
            u = self.lim_max
        if u < self.lim_min:
            u = self.lim_min

        self.prev_error = error
        self.prev_time = t
        return u














#important functions
def get_hist(img):
    hist = np.sum(img[(img.shape[0]//2)-300:,:], axis=0)
    return hist


def sliding_window(img, nwindows=9, margin=100, minpix = 1, draw_windows=True):
    left_a = []
    left_b = []
    left_c = []
    right_a = []
    right_b = []
    right_c = []
    left_fit_= np.empty(3)
    right_fit_ = np.empty(3)
    out_img = np.dstack((img, img, img))*255

    histogram = get_hist(img)
    # find peaks of left and right halves
    midpoint = int(img.shape[0]/2)+150
    leftx_base = np.argmax(histogram[:])
    # rightx_base = np.argmax(histogram[midpoint:midpoint]) + midpoint
    
    
    # Set height of windows
    
    window_height = np.int32(img.shape[0]/nwindows)
    # Identify the x and y positions of all nonzero pixels in the image
    nonzero = img.nonzero()
    nonzeroy = np.array(nonzero[0])
    nonzerox = np.array(nonzero[1])
    # Current positions to be updated for each window
    leftx_current = leftx_base
    # rightx_current = rightx_base
    
    
    # Create empty lists to receive left and right lane pixel indices
    left_lane_inds = []
    right_lane_inds = []

    # Step through the windows one by one
    for window in range(nwindows):
        # Identify window boundaries in x and y (and right and left)
        win_y_low = img.shape[0] - (window+1)*window_height
        win_y_high = img.shape[0] - window*window_height
        win_xleft_low = leftx_current - margin
        win_xleft_high = leftx_current + margin
        # win_xright_low = rightx_current - margin
        # win_xright_high = rightx_current + margin
        # Draw the windows on the visualization image
        if draw_windows == True:
            cv2.rectangle(out_img,(win_xleft_low,win_y_low),(win_xleft_high,win_y_high),
            (100,255,255), 3) 
            # cv2.rectangle(out_img,(win_xright_low,win_y_low),(win_xright_high,win_y_high),
            # (100,255,255), 3) 
        # Identify the nonzero pixels in x and y within the window
        good_left_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) & 
        (nonzerox >= win_xleft_low) &  (nonzerox < win_xleft_high)).nonzero()[0]
        # good_right_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) & 
        # (nonzerox >= win_xright_low) &  (nonzerox < win_xright_high)).nonzero()[0]
        # Append these indices to the lists
        left_lane_inds.append(good_left_inds)
        # right_lane_inds.append(good_right_inds)
        # If you found > minpix pixels, recenter next window on their mean position
        if len(good_left_inds) > minpix:
            leftx_current = np.int32(np.mean(nonzerox[good_left_inds]))
        # if len(good_right_inds) > minpix:        
        #     rightx_current = np.int32(np.mean(nonzerox[good_right_inds]))
        
        
#        if len(good_right_inds) > minpix:        
#            rightx_current = np.int(np.mean([leftx_current +900, np.mean(nonzerox[good_right_inds])]))
#        elif len(good_left_inds) > minpix:
#            rightx_current = np.int(np.mean([np.mean(nonzerox[good_left_inds]) +900, rightx_current]))
#        if len(good_left_inds) > minpix:
#            leftx_current = np.int(np.mean([rightx_current -900, np.mean(nonzerox[good_left_inds])]))
#        elif len(good_right_inds) > minpix:
#            leftx_current = np.int(np.mean([np.mean(nonzerox[good_right_inds]) -900, leftx_current]))


    # Concatenate the arrays of indices
    if not(all(len(arr) == 0 for arr in left_lane_inds) ):
        # print(left_lane_inds, "DDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDD")
        left_lane_inds = np.concatenate(left_lane_inds)
        # right_lane_inds = np.concatenate(right_lane_inds)

            # Extract left and right line pixel positions
        leftx = nonzerox[left_lane_inds]
        lefty = nonzeroy[left_lane_inds] 
        # rightx = nonzerox[right_lane_inds]
        # righty = nonzeroy[right_lane_inds] 

            # Fit a second order polynomial to each
        left_fit = np.polyfit(lefty, leftx, 2)
        # right_fit = np.polyfit(righty, rightx, 2)
            
        left_a.append(left_fit[0])
        left_b.append(left_fit[1])
        left_c.append(left_fit[2])
            
        # right_a.append(right_fit[0])
        # right_b.append(right_fit[1])
        # right_c.append(right_fit[2])
            
        left_fit_[0] = np.mean(left_a[-10:])
        left_fit_[1] = np.mean(left_b[-10:])
        left_fit_[2] = np.mean(left_c[-10:])
            
        # right_fit_[0] = np.mean(right_a[-10:])
        # right_fit_[1] = np.mean(right_b[-10:])
        # right_fit_[2] = np.mean(right_c[-10:])
            
            # Generate x and y values for plotting
        ploty = np.linspace(0, img.shape[0]-1, img.shape[0] )
        left_fitx = left_fit_[0]*ploty**2 + left_fit_[1]*ploty + left_fit_[2]
        # right_fitx = right_fit_[0]*ploty**2 + right_fit_[1]*ploty + right_fit_[2]

        out_img[nonzeroy[left_lane_inds], nonzerox[left_lane_inds]] = [255, 0, 100]
        # out_img[nonzeroy[right_lane_inds], nonzerox[right_lane_inds]] = [0, 100, 255]
        
        return out_img, (left_fitx,left_fitx), (left_fit_, left_fit_), ploty
    return 0, 0, 0, 0

def get_curve(img, leftx, rightx):
    ploty = np.linspace(0, img.shape[0]-1, img.shape[0])
    y_eval = np.max(ploty)
    ym_per_pix = 30.5/720 # meters per pixel in y dimension
    xm_per_pix = 3.7/720 # meters per pixel in x dimension

    # Fit new polynomials to x,y in world space
    left_fit_cr = np.polyfit(ploty*ym_per_pix, leftx*xm_per_pix, 2)
    right_fit_cr = np.polyfit(ploty*ym_per_pix, rightx*xm_per_pix, 2)
    # Calculate the new radii of curvature
    left_curverad = ((1 + (2*left_fit_cr[0]*y_eval*ym_per_pix + left_fit_cr[1])**2)**1.5) / np.absolute(2*left_fit_cr[0])
    right_curverad = ((1 + (2*right_fit_cr[0]*y_eval*ym_per_pix + right_fit_cr[1])**2)**1.5) / np.absolute(2*right_fit_cr[0])

    car_pos = img.shape[1]/2
    l_fit_x_int = left_fit_cr[0]*img.shape[0]**2 + left_fit_cr[1]*img.shape[0] + left_fit_cr[2]
    r_fit_x_int = right_fit_cr[0]*img.shape[0]**2 + right_fit_cr[1]*img.shape[0] + right_fit_cr[2]
    lane_center_position = (r_fit_x_int + l_fit_x_int) /2
    center = (car_pos - lane_center_position) * xm_per_pix / 10
    # Now our radius of curvature is in meters
    return (left_curverad, right_curverad, center)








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















# pid = PID(kp=0.4, ki=0.06, kd=0.0005, lim_min=-100, lim_max=100)

# Connecting to the server (Simulator)
car = avisengine.Car()
car.connect(config.SIMULATOR_IP, config.SIMULATOR_PORT)

reduce = True



# Counter variable
counter = 0

debug_mode = False



time.sleep(3)
orgin_time = time.time()

try:
 
    while(True):
        ######################## Counting the loops
        counter = counter + 1
        car.getData()
        if(counter >4):
            ############################## orginal image
            frame = car.getImage()
            cv2.imshow("frame",frame)
            frame_copy = frame.copy()
            h,w,_ = frame_copy.shape
            mid = w//2
            base = mid+250
            carSpeed = car.getSpeed()
            


            ############################ gray_scale
            gray_scale = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
            # cv2.imshow("gray", gray_scale)


            ########################## hsv frame
            hsv_scale = cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
            # cv2.imshow("hsv", hsv_scale)




            ######################### image processing

            # plt.imshow(frame_copy) 
            # plt.show()
            
            white_mask = cv2.inRange(hsv_scale,(29,100,240),(31,195,255))
            white_mask_R = cv2.inRange(frame_copy,(237,233,232),(255,255,255))
            # cv2.imshow("white_mask",white_mask)
            target = 235
            row = white_mask[target,:]
            row_R = white_mask_R[target,:]
            row_white = row == 255
            row_white_R = row_R == 255
            white_index_Left_R = np.where(row_white)[0]
            white_index_Right_R = np.where(row_white_R)[0]
            r_r_p = 0
            w_r_p = 0
            if white_index_Left_R.size > 0:
                r_r_p = np.max(white_index_Left_R)
                cv2.circle(frame_copy,(r_r_p,target),5,(0,0,255),cv2.FILLED)
            if white_index_Right_R.size > 0:
                w_r_p = np.max(white_index_Right_R)
                cv2.circle(frame_copy,(w_r_p,target),5,(0,0,255),cv2.FILLED)

            
            distance = w_r_p - r_r_p
            # cv2.imshow("frame_copy", frame_copy)
            # cv2.imshow("Frame_Right", white_index_Right_R)
            
            error = (r_r_p-190)
            # angle = pid.compute(error)  ##############PID 
           
            angle = error
            # cv2.putText(frame, f'angle: {angle}', (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            
            

            out_img, curves, lanes, ploty = sliding_window(white_mask)
            if (curves != 0):
                # cv2.imshow('outSide',out_img)
                curverad=get_curve(frame, curves[0],curves[1])
        
         
            R = curverad[0]  ################### R of cervture
            
            
            

            if (distance < 122) and (abs(angle) < 10) and (500 > R):

                angle *= 0.2
                car.setSpeed(100)
                
                print("Straight Mode!")

            else:


                if abs(angle) > 150:
                    car.setSpeed(-20)
                    print('Dangerr!!')

                if 50>R>0:
                    if 30>abs(angle)>20:
                        angle *= 0.6
                        car.setSpeed(27)
                        x = 0
                        
                    else:
                        angle *= 0.4
                        car.setSpeed(27)
                        x = 1

                # elif (distance < 122) and (abs(angle) < 10) and (350 > R):
                #         angle *= 0.2
                #         car.setSpeed(100)
                #         print("Straight Mode!")
                    
    

                elif  100>R>50:
                    angle *= 0.45
                    car.setSpeed(38)
                    x = 2
                    

                elif 150>R > 100:
                    angle *= 0.6
                    car.setSpeed(35)
                    x=3
                    

                elif 200>R>150:
                    angle *= 0.3
                    car.setSpeed(40)
                    x=4
                    

                elif 250 >R> 200:  
                    angle *= 0.4
                    car.setSpeed(60)
                    x=5
                    
                
                elif 450>R>250:         
                    angle *= 0.3    
                    car.setSpeed(30)
                    x=6
                    
                elif 800>R>450:
                        angle *= 0.2
                        car.setSpeed(20)
                        x=7
            
                else:
                        angle *= 0.75
                        car.setSpeed(60)
                        
                        x = 8
                    
                cv2.putText(frame, f'R: {int(R)}', (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                cv2.putText(frame, f'X: {x}', (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 0, 0), 2)
                cv2.putText(frame, f'Speed: {carSpeed}', (10, 155), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

                cv2.putText(frame, f'Distance: {distance}', (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)


            # car.setSpeed(50)
            car.setSteering(angle)
            cv2.imshow("frame",frame)
            
           

























            

            if cv2.waitKey(10) == ord('q'):
                break

            time.sleep(0.001)



























finally:
    timer = time.time()-orgin_time
    min = timer//60
    sec = timer- (min*60)

    print(f"{min} minutes and { sec}  seconds")
    car.stop()