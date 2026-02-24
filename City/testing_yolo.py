import avisengine
import matplotlib.pyplot as plt
import cv2
import numpy as np
from ultralytics import YOLO


car = avisengine.Car()
car.connect("127.0.0.1",25001)

counter = 0
threshold = 0.0


model = YOLO("C:/Users/NIKAN/Desktop/Projects/Avis/Simulator/City/best.pt")


while True:
    car.getData()
    if counter > 4:
        frame = car.getImage()


        results = model(frame)[0]
        
        for result in results.boxes.data.tolist():
            x1, y1, x2, y2, score, class_id = result
            if score >= threshold:
                print(x1)
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 4)
                cv2.putText(frame, results.names[int(class_id)].upper(), (int(x1), int(y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 3, cv2.LINE_AA)
        
        cv2.imshow('x',frame)
        cv2.waitKey(1)


    counter+=1
car.stop()