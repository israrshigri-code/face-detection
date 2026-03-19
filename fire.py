import cv2
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk  # Missing import for displaying images
import numpy as np

def detect_faces(image_path):
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    for (x, y, w, h) in faces:
        cv2.rectangle(image, (x, y), (x + w, y + h), (255, 0, 0), 2)

    blur_map = cv2.Laplacian(gray, cv2.CV_64F).var()
    blur_text = "Blurred" if blur_map < 100 else "Sharp"

    return image, len(faces), blur_text

def upload_picture():
    file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg *.jpeg *.png")])
    if file_path:
        processed_image, face_count, blur_status = detect_faces(file_path)
        display_result(processed_image, face_count, blur_status)

def use_webcam():
    cap = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    if not cap.isOpened():
        messagebox.showerror("Error", "Webcam not accessible.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

        blur_map = cv2.Laplacian(gray, cv2.CV_64F).var()
        blur_text = "Blurred" if blur_map < 100 else "Sharp"

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

        cv2.putText(frame, f"Faces: {len(faces)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(frame, f"Blur: {blur_text}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow('Webcam Face Detection', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

def display_result(processed_image, face_count, blur_status):
    processed_image_rgb = cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(processed_image_rgb)
    imgtk = ImageTk.PhotoImage(image=image)

    result_label.config(image=imgtk)
    result_label.image = imgtk

    face_count_label.config(text=f"Faces Detected: {face_count}")
    blur_status_label.config(text=f"Blur Status: {blur_status}")

# Initialize the main window
root = tk.Tk()
root.title("Face Detection Tool")
root.geometry("900x700")
root.configure(bg="#f0f0f0")

header_label = tk.Label(root, text="Face Detection Tool", font=("Helvetica", 20, "bold"), bg="#f0f0f0", fg="#333")
header_label.pack(pady=20)

button_frame = tk.Frame(root, bg="#f0f0f0")
button_frame.pack(pady=20)

upload_button = tk.Button(button_frame, text="Upload Picture", font=("Arial", 14), bg="#0078D7", fg="white", padx=20, pady=10, command=upload_picture)
upload_button.grid(row=0, column=0, padx=20)

webcam_button = tk.Button(button_frame, text="Use Webcam", font=("Arial", 14), bg="#0078D7", fg="white", padx=20, pady=10, command=use_webcam)
webcam_button.grid(row=0, column=1, padx=20)

result_label = tk.Label(root, bg="#f0f0f0")
result_label.pack(pady=20)

face_count_label = tk.Label(root, text="", font=("Arial", 14), bg="#f0f0f0", fg="#333")
face_count_label.pack()

blur_status_label = tk.Label(root, text="", font=("Arial", 14), bg="#f0f0f0", fg="#333")
blur_status_label.pack()

root.mainloop()