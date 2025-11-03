"""
Better ASL prediction using MediaPipe hand landmarks
Install: pip install mediapipe
"""

import cv2
import mediapipe as mp
import numpy as np

def setup_mediapipe():
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5
    )
    return hands, mp_hands

def analyze_hand_landmarks(landmarks):
    """Analyze hand landmarks to predict ASL letter"""
    
    # Extract key landmark positions
    thumb_tip = landmarks[4]
    index_tip = landmarks[8]
    middle_tip = landmarks[12]
    ring_tip = landmarks[16]
    pinky_tip = landmarks[20]
    
    # Calculate finger states (extended or folded)
    fingers = []
    
    # Thumb
    if thumb_tip.x > landmarks[3].x:
        fingers.append(1)
    else:
        fingers.append(0)
    
    # Other fingers
    for tip, pip in [(8,6), (12,10), (16,14), (20,18)]:
        if landmarks[tip].y < landmarks[pip].y:
            fingers.append(1)
        else:
            fingers.append(0)
    
    # Simple gesture recognition based on finger states
    finger_pattern = ''.join(map(str, fingers))
    
    gesture_map = {
        '00000': 'A',  # Closed fist
        '01000': 'D',  # Index up
        '01100': 'V',  # Peace sign
        '11111': 'B',  # All fingers up
        '10000': 'T',  # Thumb up
        '00111': 'W',  # Three fingers
        '01110': 'F',  # Four fingers
        '11000': 'L',  # Thumb and index
        '10001': 'Y',  # Thumb and pinky
        '00100': 'I',  # Middle finger only
    }
    
    return gesture_map.get(finger_pattern, 'X')

def main():
    hands, mp_hands = setup_mediapipe()
    cap = cv2.VideoCapture(0)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process frame
        results = hands.process(rgb_frame)
        
        # Draw green box
        cv2.rectangle(frame, (425, 100), (625, 300), (0, 255, 0), 2)
        
        prediction = 'X'
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Get prediction
                prediction = analyze_hand_landmarks(hand_landmarks.landmark)
                
                # Draw landmarks
                mp.solutions.drawing_utils.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        
        # Display prediction
        cv2.rectangle(frame, (0, 0), (70, 70), (255, 255, 255), -1)
        cv2.putText(frame, prediction, (10, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 2)
        
        cv2.imshow('ASL Detection', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()