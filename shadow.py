#Import

import mediapipe as mp
import numpy as np
import cv2
import joblib
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

#Load Trained Model + Scalar

model=joblib.load("model/shadow_clone_model.pkl")
scalar=joblib.load("model/shadow_clone_scalar.pkl")


#Load Hand Model

hand_base = python.BaseOptions(model_asset_path = 'model/hand_landmarker.task')
hand_options = vision.HandLandmarkerOptions(base_options = hand_base, num_hands = 2)

hand_detector = vision.HandLandmarker.create_from_options(hand_options)

#Load Segmentation Model

seg_base =  python.BaseOptions(model_asset_path = 'model/selfie_multiclass_256x256.tflite')
seg_options = vision.ImageSegmenterOptions( base_options = seg_base , output_category_mask = True)

segmenter = vision.ImageSegmenter.create_from_options(seg_options)

#Camera
cap =cv2.VideoCapture(0)

clone_mode = False
probability =0

print("Press q to quit")

while True:
    ret , frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame,1)
    rgb = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)

    mp_image=mp.Image(image_format=mp.ImageFormat.SRGB , data=rgb)

    #Hand Detection + Feature Extraction

    hand_result = hand_detector.detect(mp_image)
   # if hand_result.hand_landmarks:
    #    print("Hands Detected",len(hand_result.hand_landmarks))
    #else:
     #   print("No hands detected")

    feature_vector=[]
    clone_mode=False


    if hand_result.hand_landmarks and len(hand_result.hand_landmarks) == 2:
       # print("two")

        for hand in hand_result.hand_landmarks:
            wrist=hand[0]

            for landmark in hand:
                feature_vector.extend([
                    landmark.x-wrist.x,
                    landmark.y-wrist.y,
                    landmark.z-wrist.z
                ])
            
        if len(feature_vector)==126:
            features=np.array(feature_vector).reshape(1,-1)
            features_scaled=scalar.transform(features)

            prediction = model.predict(features_scaled)[0] # [0] bcz it return array([obj]) so we reuire only obj where obj= 1 or 0
            probability= model.predict_proba(features_scaled)[0][1]

            #print("Prediction: ",prediction," Probability: ",probability)

            if prediction==True and probability>0.90:
                clone_mode=True 

    #Clone mode

    if clone_mode:
        seg_result = segmenter.segment(mp_image)

        mask = seg_result.category_mask.numpy_view()

        mask = cv2.resize(mask,(frame.shape[1],frame.shape[0]))
        mask=mask.astype(np.uint8)
        
        condition=mask!=0

        #black_bg = np.zeros_like(frame)
        #person=np.where(condition[...,None],frame,0)

        person=np.zeros_like(frame)
        person[condition]=frame[condition]


        h,w, _ = frame.shape
        shift_amount = int(w*0.35)

        #Create 2 Clones
        clone_left=np.roll(person,-shift_amount,axis=1)
        clone_right=np.roll(person,shift_amount,axis=1)

        output = frame.copy()

        left_mask=clone_left>0
        right_mask=clone_right>0

        output[left_mask]=clone_left[left_mask]
        output[right_mask]=clone_right[right_mask]

        #output=cv2.addWeighted(output,1.0,clone_left,0.7,0)
        #output=cv2.addWeighted(output,1.0,clone_right,0.7,0)


        cv2.putText(
            output,"Shadow Clone Activated",(50,100),cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,0,255),3
        )
        display_frame=output

       # print("mask",np.unique(mask))
    else:
        display_frame=frame

    
    # Show Confidence
    cv2.putText(
        display_frame,f"Confidence: {round(probability,2)}",(30,50),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,0),0
    )

    cv2.imshow("Shadow Clone",display_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

