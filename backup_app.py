from flask import Flask, Response, render_template, request
from flask_socketio import SocketIO
import cv2
import numpy as np
import json
from datetime import datetime, timedelta
from twilio.rest import Client
import os
import threading
import time

app = Flask(__name__)
socketio = SocketIO(app)

class SimpleFaceRecognitionSystem:
    def __init__(self):
        # Initialize status_log first to prevent AttributeError
        self.status_log = []
        
        # Initialize Haar Cascade for face detection
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt.xml')
        if self.face_cascade.empty():
            self.log_status("Error: Failed to load face cascade classifier.", "ERROR")
        
        # Initialize LBPH Face Recognizer
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.recognizer_trained = False  # Track if recognizer is trained
        
        # Face recognition data
        self.known_face_templates = []
        self.known_face_names = []
        self.load_face_data()
        
        # Twilio SMS setup (replace with your credentials)
        self.twilio_client = Client("YOUR_TWILIO_ACCOUNT_SID", "YOUR_TWILIO_AUTH_TOKEN")
        self.twilio_from = "YOUR_TWILIO_PHONE_NUMBER"
        self.twilio_to = "YOUR_RECIPIENT_PHONE_NUMBER"
        
        # Camera and state
        self.camera_active = False
        self.cap = None
        self.face_recognition_enabled = False
        self.unknown_start_time = None
        self.unknown_duration_threshold = 5  # seconds
        self.sms_sent = False
        
        # Thread lock for camera
        self.lock = threading.Lock()
    
    def log_status(self, message, level="INFO"):
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_entry = f"{timestamp} {level}: {message}"
        self.status_log.append(log_entry)
        if len(self.status_log) > 20:
            self.status_log.pop(0)
        socketio.emit('log_update', {'log': log_entry})
    
    def detect_and_recognize_faces(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)  # Improve contrast
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.05, 
            minNeighbors=6, 
            minSize=(50, 50)
        )
        
        self.log_status(f"Detected {len(faces)} faces", "INFO")
        unknown_detected = False
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            face_roi = gray[y:y + h, x:x + w]
            
            if self.face_recognition_enabled and self.known_face_templates and self.recognizer_trained:
                try:
                    label, confidence = self.recognizer.predict(face_roi)
                    self.log_status(f"Recognition attempt: label={label}, confidence={confidence:.2f}", "DEBUG")
                    if confidence < 100:  # Adjust threshold based on testing
                        name = self.known_face_names[label]
                        cv2.putText(frame, f"{name} ({confidence:.2f})", (x, y - 10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        self.unknown_start_time = None
                        self.sms_sent = False
                    else:
                        cv2.putText(frame, f"UNKNOWN ({confidence:.2f})", (x, y - 10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                        unknown_detected = True
                except Exception as e:
                    self.log_status(f"Recognition error: {str(e)}", "ERROR")
                    cv2.putText(frame, "Recognition Error", (x, y - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    unknown_detected = True
            else:
                reason = "Recognition disabled" if not self.face_recognition_enabled else "No trained templates"
                cv2.putText(frame, f"Face Detected ({reason})", (x, y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                unknown_detected = True if self.face_recognition_enabled else False
        
        # Handle unknown face duration and SMS
        if self.face_recognition_enabled and unknown_detected:
            if self.unknown_start_time is None:
                self.unknown_start_time = datetime.now()
            elif (datetime.now() - self.unknown_start_time).total_seconds() > self.unknown_duration_threshold:
                if not self.sms_sent:
                    self.send_sms("Unknown face detected for over 5 seconds!")
                    self.sms_sent = True
        else:
            self.unknown_start_time = None
            self.sms_sent = False
        
        return frame
    
    def send_sms(self, message):
        try:
            self.twilio_client.messages.create(
                body=message,
                from_=self.twilio_from,
                to=self.twilio_to
            )
            self.log_status("SMS sent: Unknown face alert", "SUCCESS")
        except Exception as e:
            self.log_status(f"SMS failed: {str(e)}", "ERROR")
    
    def add_face_template(self, frame, name):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=6, minSize=(50, 50))
        
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            face_roi = gray[y:y + h, x:x + w]
            # Temporarily add the new template and name
            temp_templates = self.known_face_templates + [face_roi]
            temp_names = self.known_face_names + [name]
            # Train the recognizer
            try:
                labels = [i for i in range(len(temp_names))]
                self.recognizer.train(temp_templates, np.array(labels))
                # If training succeeds, update the lists and save
                self.known_face_templates = temp_templates
                self.known_face_names = temp_names
                self.recognizer_trained = True
                self.save_face_data()
                self.log_status(f"Added face for {name}", "SUCCESS")
                if self.known_face_names.count(name) < 5:
                    self.log_status(f"Consider adding more images for {name} to improve accuracy", "INFO")
                return True
            except Exception as e:
                self.log_status(f"Error training recognizer: {str(e)}", "ERROR")
                return False
        self.log_status("No face detected for template addition", "ERROR")
        return False
    
    def save_face_data(self):
        try:
            if len(self.known_face_templates) != len(self.known_face_names):
                self.log_status("Mismatch between templates and names, not saving", "ERROR")
                return False
            data = {
                'names': self.known_face_names
            }
            with open('face_recognition_data.json', 'w') as f:
                json.dump(data, f)
            # Save templates as separate images
            os.makedirs('face_templates', exist_ok=True)
            for i, template in enumerate(self.known_face_templates):
                cv2.imwrite(f'face_templates/template_{i}.png', template)
            self.log_status("Face data saved successfully", "SUCCESS")
            return True
        except Exception as e:
            self.log_status(f"Error saving face data: {str(e)}", "ERROR")
            return False
    
    def load_face_data(self):
        try:
            self.known_face_templates = []
            self.known_face_names = []
            self.recognizer_trained = False
            if os.path.exists('face_recognition_data.json'):
                with open('face_recognition_data.json', 'r') as f:
                    data = json.load(f)
                self.known_face_names = data.get('names', [])
                for i in range(len(self.known_face_names)):
                    template_path = f'face_templates/template_{i}.png'
                    if os.path.exists(template_path):
                        template = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
                        if template is not None:
                            self.known_face_templates.append(template)
                        else:
                            self.log_status(f"Failed to load template_{i}.png", "ERROR")
                            self.known_face_names[i] = None  # Mark as invalid
                    else:
                        self.log_status(f"Template file template_{i}.png not found", "ERROR")
                        self.known_face_names[i] = None
                # Remove invalid entries
                valid_pairs = [(t, n) for t, n in zip(self.known_face_templates, self.known_face_names) if n is not None]
                if valid_pairs:
                    self.known_face_templates, self.known_face_names = zip(*valid_pairs)
                    self.known_face_templates = list(self.known_face_templates)
                    self.known_face_names = list(self.known_face_names)
                    labels = [i for i in range(len(self.known_face_names))]
                    try:
                        self.recognizer.train(self.known_face_templates, np.array(labels))
                        self.recognizer_trained = True
                        self.log_status(f"Trained recognizer with {len(self.known_face_names)} face templates", "SUCCESS")
                    except Exception as e:
                        self.log_status(f"Error training recognizer on load: {str(e)}", "ERROR")
                        self.recognizer_trained = False
                        self.known_face_templates = []
                        self.known_face_names = []
                else:
                    self.recognizer_trained = False
                    self.known_face_templates = []
                    self.known_face_names = []
                    self.log_status("No valid face templates found", "INFO")
            else:
                self.log_status("No face data file found", "INFO")
        except Exception as e:
            self.log_status(f"Error loading face data: {str(e)}", "ERROR")
            self.known_face_templates = []
            self.known_face_names = []
            self.recognizer_trained = False
    
    def start_camera(self):
        with self.lock:
            if not self.camera_active:
                # Try different camera indices
                for index in [0, 1, 2]:
                    self.cap = cv2.VideoCapture(index)
                    if self.cap.isOpened():
                        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                        self.camera_active = True
                        self.log_status(f"Camera started (index {index})", "SUCCESS")
                        return
                    self.cap.release()
                self.cap = None
                self.log_status("Failed to initialize camera on indices 0, 1, 2", "ERROR")
    
    def stop_camera(self):
        with self.lock:
            if self.camera_active:
                self.camera_active = False
                if self.cap is not None:
                    self.cap.release()
                    self.cap = None
                self.log_status("Camera stopped", "INFO")

system = SimpleFaceRecognitionSystem()

def generate_frames():
    while system.camera_active and system.cap is not None:
        with system.lock:
            if not system.cap.isOpened():
                system.log_status("Camera disconnected", "ERROR")
                break
            ret, frame = system.cap.read()
            if not ret:
                system.log_status("Failed to capture frame", "ERROR")
                break
            frame = cv2.flip(frame, 1)
            frame = system.detect_and_recognize_faces(frame)
            ret, buffer = cv2.imencode('.jpg', frame)
            if not ret:
                system.log_status("Failed to encode frame", "ERROR")
                break
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        time.sleep(0.033)  # ~30 FPS

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    if system.camera_active and system.cap is not None and system.cap.isOpened():
        return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')
    system.log_status("Video feed requested but camera not active", "ERROR")
    return Response("Camera is not active or not initialized", status=400)

@app.route('/start_camera', methods=['POST'])
def start_camera():
    system.start_camera()
    return {"status": "Camera started"}

@app.route('/stop_camera', methods=['POST'])
def stop_camera():
    system.stop_camera()
    return {"status": "Camera stopped"}

@app.route('/toggle_recognition', methods=['POST'])
def toggle_recognition():
    enabled = request.form.get('enabled') == 'true'
    system.face_recognition_enabled = enabled
    system.log_status(f"Face recognition {'enabled' if enabled else 'disabled'}", "INFO")
    return {"status": f"Recognition {'enabled' if enabled else 'disabled'}"}

@app.route('/add_face', methods=['POST'])
def add_face():
    name = request.form.get('name')
    if not name:
        system.log_status("No name provided", "ERROR")
        return {"status": "Error: No name provided"}, 400
    if system.camera_active and system.cap is not None and system.cap.isOpened():
        ret, frame = system.cap.read()
        if ret:
            success = system.add_face_template(frame, name)
            return {"status": "Face added" if success else "No face detected"}
        system.log_status("Failed to capture frame", "ERROR")
        return {"status": "Failed to capture frame"}, 400
    system.log_status("Camera not active for face addition", "ERROR")
    return {"status": "Camera not active"}, 400

@socketio.on('connect')
def handle_connect():
    for log in system.status_log[-10:]:
        socketio.emit('log_update', {'log': log})

if __name__ == '__main__':
    os.makedirs('face_templates', exist_ok=True)  # Create directory for face templates
    socketio.run(app, debug=True, host='0.0.0.0', port=5000)