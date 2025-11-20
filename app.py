import torch
import numpy as np
import io
import base64
import re #to clean the image data
from flask import Flask, request, jsonify
from flask_cors import CORS #to handle cross-origin resource sharing
from PIL import Image, ImageOps
from lc_model import LinearClassifier
from cnn_model import CNNClassifier

app = Flask(__name__)
CORS(app) #enable CORS for all routes

# --- LOAD LC MODEL ---
print("Loading LC model...")
#create model instance and load saved weights
lc_model = LinearClassifier()
lc_model.load_state_dict(torch.load('lc_mnist_model.pth', map_location=torch.device('cpu')))
#set model to evaluation mode
lc_model.eval()
print("LC Model loaded.")

# --- LOAD CNN MODEL ---
print("Loading CNN model...")
#create model instance and load saved weights
cnn_model = CNNClassifier()
cnn_model.load_state_dict(torch.load('cnn_mnist_model.pth', map_location=torch.device('cpu')))
#set model to evaluation mode
cnn_model.eval()
print("CNN Model loaded.")

#A simple endpoint to route all requests from /predict URl to it
@app.route('/predict', methods=['POST'])
def endpoint():
    #data variable
    data = request.get_json()
    #access values to get base64 image string from dictionary
    image_data = data['image']
    #clean the base64 string to remove the prefix using re
    image_strip = re.sub('^data:image/.+;base64,', '', image_data)

    #decode the image
    image_bytes = base64.b64decode(image_strip)

    #get the model type from the request, default to 'cnn' if not provided
    model_type = data.get('model_type', 'cnn')

    #convert the bytes data to a PIL image
    img = Image.open(io.BytesIO(image_bytes)).convert('L') #convert to grayscale

    #preprocess the image for our expected input
    img = ImageOps.invert(img) #invert colors
    img = img.resize((28, 28), Image.Resampling.LANCZOS) #resize to 28x28 with highest quality downscaling
    #img.save("debug_image.png") saving for debugging purposes
    img_array = np.array(img) / 255.0 #normalize pixel values to [0, 1]
    # Create the tensor (0 to 1)
    img_tensor = torch.tensor(img_array, dtype=torch.float32)

    # Apply standard MNIST normalization manually
    # (value - mean) / std
    img_tensor = (img_tensor - 0.1307) / 0.3081

    # Add dimensions
    img_tensor = img_tensor.unsqueeze(0).unsqueeze(0)
    
    #"throw the ball"
    with torch.no_grad(): #import for performance, skip gradient calculations
        if model_type == 'cnn':
            print("Using CNN model for prediction.")
            outputs = cnn_model(img_tensor) # Use the CNN
        else:
            print("Using LC model for prediction.")
            outputs = lc_model(img_tensor)  # Use the Linear Classifier
        _, predicted = torch.max(outputs.data, 1) #index of the max log-probability
        prediction = predicted.item() #get the integer value
        #return the prediction as JSON
        return jsonify({'prediction': prediction})
