import tkinter as tk
from tkinter import messagebox
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import tensorflow as tf
import os

class MNISTGui:
    def __init__(self, root):
        self.root = root
        self.root.title("MNIST Digit Recognizer (ANN)")
        
        # Load the model
        model_path = 'mnist_ann_model.h5'
        if not os.path.exists(model_path):
            messagebox.showerror("Error", f"Model file '{model_path}' not found. Please run the ANN notebook first.")
            self.root.destroy()
            return
         
        # Correcting model loading
        self.model = tf.keras.models.load_model(model_path)
        
        self.setup_ui()
        
    def setup_ui(self):
        # Canvas for drawing
        self.canvas = tk.Canvas(self.root, width=280, height=280, bg="white", cursor="cross")
        self.canvas.grid(row=0, column=0, pady=10, padx=10, columnspan=2)
        
        # Internal image for PIL processing
        self.image = Image.new("L", (280, 280), "white")
        self.draw = ImageDraw.Draw(self.image)
        
        self.canvas.bind("<B1-Motion>", self.paint)
        
        # Buttons
        self.btn_predict = tk.Button(self.root, text="Predict", command=self.predict_digit, bg="#4CAF50", fg="white", font=("Arial", 12, "bold"))
        self.btn_predict.grid(row=1, column=0, pady=10, padx=5, sticky="ew")
        
        self.btn_clear = tk.Button(self.root, text="Clear", command=self.clear_canvas, bg="#f44336", fg="white", font=("Arial", 12, "bold"))
        self.btn_clear.grid(row=1, column=1, pady=10, padx=5, sticky="ew")
        
        # Result Label
        self.lbl_result = tk.Label(self.root, text="Draw a digit!", font=("Arial", 16))
        self.lbl_result.grid(row=2, column=0, columnspan=2, pady=10)

    def paint(self, event):
        x1, y1 = (event.x - 10), (event.y - 10)
        x2, y2 = (event.x + 10), (event.y + 10)
        self.canvas.create_oval(x1, y1, x2, y2, fill="black", outline="black")
        self.draw.ellipse([x1, y1, x2, y2], fill="black")

    def clear_canvas(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (280, 280), "white")
        self.draw = ImageDraw.Draw(self.image)
        self.lbl_result.config(text="Draw a digit!")

    def predict_digit(self):
        # Preprocess the image
        img = self.image.resize((28, 28))
        img = ImageOps.invert(img) # Invert because we draw black on white, but MNIST is white on black
        img_array = np.array(img) / 255.0
        img_array = img_array.reshape(1, 28, 28)
        
        # Predict
        prediction = self.model.predict(img_array)
        digit = np.argmax(prediction)
        confidence = np.max(prediction)
        
        self.lbl_result.config(text=f"Prediction: {digit} ({confidence*100:.2f}%)")

if __name__ == "__main__":
    root = tk.Tk()
    app = MNISTGui(root)
    root.mainloop()
