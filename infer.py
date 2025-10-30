import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.preprocessing.image import img_to_array
from playsound import playsound
import os
import asyncio
import threading

fps = 10
width = 640
height = 320
model_path = 'models/driver_distraction_model_v1_ft.h5'
tflite_model_path = 'models/tflite_driver_distraction_model_v1_ft.tflite'
n_warning_audios = 3
distraction_threshold = 6 # seconds
confidence_threshold = 0.85
threads = []

class_names = [
    "safe driving",
    "phone use",
    "phone use",
    "phone use",
    "phone use",
    "operating the radio",
    "drinking",
    "reaching behind",
    "hair and makeup",
    "talking to passenger"
]

def predict_tflite(interpreter, image):
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    interpreter.set_tensor(input_details[0]['index'], image)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details[0]['index'])
    return output_data

def play_warning_audio():
    audio_path = os.path.join(
        os.getcwd(), 
        f'audios/warning{np.random.randint(1, n_warning_audios + 1)}.mp3')
    print("Playing audio:", audio_path)
    playsound(audio_path, block=True)

def play_warning_audio_labeled(idx):
    if (idx != 0):
        audio_path = os.path.join(
            os.getcwd(), 
            f'audios/warning_labeled{idx}.mp3')
        print("Playing audio:", audio_path)
        playsound(audio_path, block=True)
    

cap = cv2.VideoCapture(0)
# model = load_model('models/driver_distraction_model_v1_ft.h5')
tflite_interpreter = tf.lite.Interpreter(model_path=tflite_model_path)
tflite_interpreter.allocate_tensors()
datagen = ImageDataGenerator(rescale=1./255)

cap.set(cv2.CAP_PROP_FPS, fps)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

counter = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # rotate the frame 180 degrees
    frame = cv2.rotate(frame, cv2.ROTATE_180)
    
    # Predict the class of the frame
    image = cv2.resize(frame, (224, 224))
    image = img_to_array(image)
    image = np.expand_dims(image, axis=0)
    preds = predict_tflite(tflite_interpreter, image)
    
    class_idx = np.argmax(preds[0])
    confidence = preds[0][class_idx]
    label = f"Class: {class_names[class_idx]}"

    cv2.rectangle(frame, (0,0), (300,50), (0,0,0), -1)
    
    cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow('Driver Distraction Detection', frame)

    # if the driver is distracted for more than some number of seconds, make a sound
    if class_idx != 0 and confidence >= confidence_threshold:
        counter += 1
        if counter >= fps * distraction_threshold:
            print("! Driver is distracted.")
            threads.append(threading.Thread(target=play_warning_audio_labeled, args=(class_idx,)))
            threads[-1].start()
            counter = 0
    else:
        counter = 0

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
for t in threads:
    t.join()
