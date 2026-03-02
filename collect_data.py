#Import

import cv2
import numpy as np
import mediapipe as mp
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

#   Config

model_path = "model/hand_landmarker.task"
countdown_sec = 3
samples_per_capture = 17
capture_interval=0.1
min_threshold=0.017

#State
state_idle=0
state_countdown=1
state_capture=2

state=state_idle
capture_mode =None
capture_start_time=0
last_capture_time=0
capture_sample=0
previous_feature_vectore=None


#Load the Hand Model

hand_base = python.BaseOptions(model_asset_path = model_path)
hand_options = vision.HandLandmarkerOptions(base_options = hand_base, num_hands = 2)

hand_detector = vision.HandLandmarker.create_from_options(hand_options)

#Data Storage

data = []
labels=[]

correct_count = 0
wrong_count = 0

#Capture State

#capture_mode = None #it wwill have 3 options none,0,1
#capture_start_time = 0  #For help in countdown
#capture_sample = 0

#Camera

cap = cv2.VideoCapture(0)

print("\nInstructions")
print("Press C for correct pose")
print("Press W for wrong pose")
print("Press Q to Quit\n")

while True:
    ret , frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame,1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = hand_detector.detect(mp_image)
    feature_vector = []

    #Feature Extraction
    if result.hand_landmarks and len(result.hand_landmarks)==2: #because of None we used 2 condition here
        for hand in result.hand_landmarks:
            wrist = hand[0]
            
            for landmark in hand:
                feature_vector.extend([
                    landmark.x-wrist.x,
                    landmark.y-wrist.y,
                    landmark.z-wrist.z
                ])
        
        cv2.putText(frame,"Two Hands Detected",(30,50),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,0),2)
    else:
        cv2.putText(frame,"Show Both Hands",(30,50),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,0,255),2)
    current_time = time.time()
    #STATE

    #Countdown

    if state== state_countdown:
        remaining = countdown_sec-(current_time-capture_start_time)

        if remaining>0:
            cv2.putText(frame,f"Capturing in {int(remaining)+1}",(30,100),
                        cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,0),2
                        )
        else:
            state=state_capture
            capture_sample=0
            previous_feature_vectore=None
            last_capture_time=0
            print("Capture Started")
    #Capture
    elif state ==state_capture:
        if (current_time-last_capture_time)>capture_interval:

            if len(feature_vector)==126:

                #Duplicate Prevention
                if previous_feature_vectore is not None:
                    diff = np.linalg.norm(
                        np.array(feature_vector)-np.array(previous_feature_vectore)
                    )
                    if diff < min_threshold:
                        continue
                data.append(feature_vector)
                labels.append(capture_mode)
                previous_feature_vectore=feature_vector
                last_capture_time=current_time
                capture_sample +=1

                if capture_mode==1:
                    correct_count+=1
                else:
                    wrong_count+=1
                
                print(f"Captured: {capture_sample}")

                if capture_sample>=samples_per_capture :
                    print("Capture complete\n")
                    state=state_idle
                    capture_mode=None
                    capture_sample=0
    
    #Display Counts
    cv2.putText(frame,f"Correct: {correct_count}",(30,150),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,0),2)
    cv2.putText(frame,f"Wrong: {wrong_count}",(30,180),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,0),2)

    cv2.imshow("Dataset Collection",frame)

    key = cv2.waitKey(1)& 0xFF

    #Key Press

    if key == ord('c') and state==state_idle:
        capture_mode=1
        state=state_capture
        capture_start_time=current_time
    elif key == ord('w') and state==state_idle:
        capture_mode=0
        state=state_capture
        capture_start_time=current_time
    elif key == ord('q'):
        break

#Save Dataset
cap.release()
cv2.destroyAllWindows()

X=np.array(data)
Y=np.array(labels)

np.save("data/X.npy",X)
np.save("data/Y.npy",Y)

print("Dataset saved successfully:")
print("Total Correct: ",correct_count)
print("Total Wrong: ",wrong_count)