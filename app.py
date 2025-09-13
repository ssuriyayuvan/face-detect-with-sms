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
        self.status_log = []
        self.last_face_count = None
        self.last_face_count_time = None
        self.face_count_log_interval = 5
        
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt.xml')
        if self.face_cascade.empty():
            self.log_status("Failed to load face cascade classifier.", "ERROR", ui_visible=True)
        
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.recognizer_trained = False
        
        self.known_face_templates = []
        self.known_face_names = []
        self.load_face_data()
        
        self.twilio_client = Client("ACCOUNT_ID", "TOKEN")
        self.twilio_from = "FROM_NUMBER"
        self.twilio_to = "TO_NUMBER"
        
        self.camera_active = False
        self.cap = None
        self.face_recognition_enabled = False
        self.unknown_start_time = None
        self.unknown_duration_threshold = 5
        self.sms_sent = False
        
        self.lock = threading.Lock()
    
    def log_status(self, message, level="INFO", ui_visible=True):
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_entry = f"{timestamp} {level}: {message}"
        self.status_log.append(log_entry)
        if len(self.status_log) > 20:
            self.status_log.pop(0)
        if ui_visible and level in ["INFO", "SUCCESS", "ERROR"]:
            socketio.emit('log_update', {'log': log_entry, 'level': level})
    
    def debug_log(self, message):
        self.log_status(message, "DEBUG", ui_visible=False)
    
    def detect_and_recognize_faces(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.05, 
            minNeighbors=6, 
            minSize=(50, 50)
        )
        
        current_time = datetime.now()
        face_count = len(faces)
        if (self.last_face_count != face_count or 
            self.last_face_count_time is None or 
            (current_time - self.last_face_count_time).total_seconds() > self.face_count_log_interval):
            self.log_status(f"Detected {face_count} faces", ui_visible=False)
            self.last_face_count = face_count
            self.last_face_count_time = current_time
        
        unknown_detected = False
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            face_roi = gray[y:y + h, x:x + w]
            
            if self.face_recognition_enabled and self.known_face_templates and self.recognizer_trained:
                try:
                    label, confidence = self.recognizer.predict(face_roi)
                    self.debug_log(f"Recognition attempt: label={label}, confidence={confidence:.2f}")
                    if confidence < 100:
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
                    self.log_status(f"Recognition error: {str(e)}", "ERROR", ui_visible=True)
                    cv2.putText(frame, "Recognition Error", (x, y - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    unknown_detected = True
            else:
                reason = "Recognition disabled" if not self.face_recognition_enabled else "No trained templates"
                cv2.putText(frame, f"Face Detected ({reason})", (x, y - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                unknown_detected = True if self.face_recognition_enabled else False
        
        if self.face_recognition_enabled and unknown_detected:
            if self.unknown_start_time is None:
                self.unknown_start_time = datetime.now()
                self.log_status("Unknown face detected, starting timer", "INFO", ui_visible=True)
            elif (datetime.now() - self.unknown_start_time).total_seconds() > self.unknown_duration_threshold:
                if not self.sms_sent:
                    self.send_sms("Unknown face detected for over 5 seconds!")
                    self.sms_sent = True
        else:
            if self.unknown_start_time is not None:
                self.log_status("Unknown face no longer detected, resetting timer", "INFO", ui_visible=True)
                self.unknown_start_time = None
                self.sms_sent = False
        
        return frame
    
    def send_sms(self, message):
        try:
            sms = self.twilio_client.messages.create(
                body=message,
                from_=self.twilio_from,
                to=self.twilio_to
            )
            self.log_status(f"SMS sent: {message} (SID: {sms.sid})", "SUCCESS", ui_visible=True)
        except Exception as e:
            self.log_status(f"SMS failed: {str(e)}", "ERROR", ui_visible=True)
    
    def add_face_template(self, frame, name):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=6, minSize=(50, 50))
        
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            face_roi = gray[y:y + h, x:x + w]
            temp_templates = self.known_face_templates + [face_roi]
            temp_names = self.known_face_names + [name]
            try:
                labels = [i for i in range(len(temp_names))]
                self.recognizer.train(temp_templates, np.array(labels))
                self.known_face_templates = temp_templates
                self.known_face_names = temp_names
                self.recognizer_trained = True
                self.save_face_data()
                self.log_status(f"Added face for {name}", "SUCCESS", ui_visible=True)
                if self.known_face_names.count(name) < 5:
                    self.log_status(f"Consider adding more images for {name} to improve accuracy", "INFO", ui_visible=True)
                return True
            except Exception as e:
                self.log_status(f"Error training recognizer: {str(e)}", "ERROR", ui_visible=True)
                return False
        self.log_status("No face detected for template addition", "ERROR", ui_visible=True)
        return False
    
    def save_face_data(self):
        try:
            if len(self.known_face_templates) != len(self.known_face_names):
                self.log_status("Mismatch between templates and names, not saving", "ERROR", ui_visible=True)
                return False
            data = {
                'names': self.known_face_names
            }
            with open('face_recognition_data.json', 'w') as f:
                json.dump(data, f)
            os.makedirs('face_templates', exist_ok=True)
            for i, template in enumerate(self.known_face_templates):
                cv2.imwrite(f'face_templates/template_{i}.png', template)
            self.log_status("Face data saved successfully", "SUCCESS", ui_visible=True)
            return True
        except Exception as e:
            self.log_status(f"Error saving face data: {str(e)}", "ERROR", ui_visible=True)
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
                            self.log_status(f"Failed to load template_{i}.png", "ERROR", ui_visible=True)
                            self.known_face_names[i] = None
                    else:
                        self.log_status(f"Template file template_{i}.png not found", "ERROR", ui_visible=True)
                        self.known_face_names[i] = None
                valid_pairs = [(t, n) for t, n in zip(self.known_face_templates, self.known_face_names) if n is not None]
                if valid_pairs:
                    self.known_face_templates, self.known_face_names = zip(*valid_pairs)
                    self.known_face_templates = list(self.known_face_templates)
                    self.known_face_names = list(self.known_face_names)
                    labels = [i for i in range(len(self.known_face_names))]
                    try:
                        self.recognizer.train(self.known_face_templates, np.array(labels))
                        self.recognizer_trained = True
                        self.log_status(f"Trained recognizer with {len(self.known_face_names)} face templates", "SUCCESS", ui_visible=True)
                    except Exception as e:
                        self.log_status(f"Error training recognizer on load: {str(e)}", "ERROR", ui_visible=True)
                        self.recognizer_trained = False
                        self.known_face_templates = []
                        self.known_face_names = []
                else:
                    self.recognizer_trained = False
                    self.known_face_templates = []
                    self.known_face_names = []
                    self.log_status("No valid face templates found", "INFO", ui_visible=True)
            else:
                self.log_status("No face data file found", "INFO", ui_visible=True)
        except Exception as e:
            self.log_status(f"Error loading face data: {str(e)}", "ERROR", ui_visible=True)
            self.known_face_templates = []
            self.known_face_names = []
            self.recognizer_trained = False
    
    def start_camera(self):
        with self.lock:
            if not self.camera_active:
                self.log_status("Attempting to start camera...", "INFO", ui_visible=True)
                for index in [0, 1, 2]:
                    self.cap = cv2.VideoCapture(index)
                    if self.cap.isOpened():
                        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                        # Wait longer to ensure camera is fully initialized
                        time.sleep(1)
                        # Verify camera is still open and can read a frame
                        for _ in range(3):  # Retry up to 3 times
                            ret, _ = self.cap.read()
                            if ret:
                                self.camera_active = True
                                self.log_status(f"Camera started (index {index})", "SUCCESS", ui_visible=True)
                                return
                            time.sleep(0.5)
                        self.cap.release()
                    self.cap.release()
                self.cap = None
                self.log_status("Failed to initialize camera on indices 0, 1, 2", "ERROR", ui_visible=True)

    def stop_camera(self):
        with self.lock:
            if self.camera_active:
                self.camera_active = False
                if self.cap is not None:
                    self.cap.release()
                    self.cap = None
                self.log_status("Camera stopped", "SUCCESS", ui_visible=True)

system = SimpleFaceRecognitionSystem()

def generate_frames():
    retry_count = 0
    max_retries = 5
    while system.camera_active and system.cap is not None:
        with system.lock:
            if not system.cap.isOpened():
                system.log_status("Camera disconnected", "ERROR", ui_visible=True)
                break
            ret, frame = system.cap.read()
            if not ret:
                retry_count += 1
                if retry_count >= max_retries:
                    system.log_status("Failed to capture frame after retries", "ERROR", ui_visible=True)
                    break
                time.sleep(0.2)  # Brief delay before retry
                continue
            retry_count = 0  # Reset retries on success
            frame = cv2.flip(frame, 1)
            frame = system.detect_and_recognize_faces(frame)
            ret, buffer = cv2.imencode('.jpg', frame)
            if not ret:
                system.log_status("Failed to encode frame", "ERROR", ui_visible=True)
                break
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        time.sleep(0.033)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    if system.camera_active and system.cap is not None and system.cap.isOpened():
        return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')
    system.log_status("Video feed requested but camera not active", "ERROR", ui_visible=True)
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
    system.log_status(f"Face recognition {'enabled' if enabled else 'disabled'}", "SUCCESS", ui_visible=True)
    return {"status": f"Recognition {'enabled' if enabled else 'disabled'}"}

@app.route('/add_face', methods=['POST'])
def add_face():
    name = request.form.get('name')
    if not name:
        system.log_status("No name provided", "ERROR", ui_visible=True)
        return {"status": "Error: No name provided"}, 400
    if system.camera_active and system.cap is not None and system.cap.isOpened():
        ret, frame = system.cap.read()
        if ret:
            success = system.add_face_template(frame, name)
            return {"status": "Face added" if success else "No face detected"}
        system.log_status("Failed to capture frame", "ERROR", ui_visible=True)
        return {"status": "Failed to capture frame"}, 400
    system.log_status("Camera not active for face addition", "ERROR", ui_visible=True)
    return {"status": "Camera not active"}, 400

@socketio.on('connect')
def handle_connect():
    for log in system.status_log[-10:]:
        if any(level in log for level in ["INFO", "SUCCESS", "ERROR"]):
            level = log.split(' ')[1].strip(':')
            socketio.emit('log_update', {'log': log, 'level': level})

@socketio.on('toggle_debug')
def handle_toggle_debug(data):
    show_debug = data.get('show_debug', False)
    if show_debug:
        for log in system.status_log[-10:]:
            level = log.split(' ')[1].strip(':')
            socketio.emit('log_update', {'log': log, 'level': level})

if __name__ == '__main__':
    os.makedirs('face_templates', exist_ok=True)
    socketio.run(app, debug=True, host='0.0.0.0', port=5000)