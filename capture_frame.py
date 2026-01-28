import time
import cv2
import avisengine
import config
import numpy as np
import os




car = avisengine.Car()
car.connect(config.SIMULATOR_IP, config.SIMULATOR_PORT)


orgin_time = time.time()

counter = 0
save_dir = "images"
os.makedirs(save_dir, exist_ok=True)

try:
 
    while(True):
        ######################## Counting the loops
        counter = counter + 1
        car.getData()
        if(counter >4):
            ############################## orginal image
    
            frame = car.getImage()
            cv2.imshow("frame",frame)
            img_path = os.path.join(save_dir, f"img_{counter}.jpg")
            cv2.imwrite(img_path, frame)
           
      
            
           










            

            if cv2.waitKey(10) == ord('q'):
                break

            time.sleep(0.001)

finally:
    timer = time.time()-orgin_time
    min = timer//60
    sec = timer- (min*60)

    print(f"{min} minutes and { sec}  seconds")
    car.stop()