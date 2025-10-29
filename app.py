import torch
import numpy as np
import io
import base64
import re #to clean the image data
from flask import Flask, request, jsonify
from flask_cors import CORS #to handle cross-origin resource sharing
from PIL import Image, ImageOps
from model import LinearClassifier

app = Flask(__name__)
CORS(app) #enable CORS for all routes

print("Loading model...")
#create model instance and load saved weights
model = LinearClassifier()
model.load_state_dict(torch.load('linear_model.pth', map_location=torch.device('cpu')))
#set model to evaluation mode
model.eval()
print("Model loaded and ready.")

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
    #convert the bytes data to a PIL image
    img = Image.open(io.BytesIO(image_bytes)).convert('L') #convert to grayscale

    #preprocess the image for our expected input
    img = ImageOps.invert(img) #invert colors
    img = img.resize((28, 28), Image.Resampling.LANCZOS) #resize to 28x28 with highest quality downscaling
    #img.save("debug_image.png") saving for debugging purposes
    img_array = np.array(img) / 255.0 #normalize pixel values to [0, 1]
    img_tensor = torch.tensor(img_array, dtype=torch.float32).unsqueeze(0).unsqueeze(0) #add batch and channel dimensions for pytorch
    
    #"throw the ball"
    with torch.no_grad(): #import for performance, skip gradient calculations
        outputs = model(img_tensor)
        _, predicted = torch.max(outputs.data, 1) #index of the max log-probability
        prediction = predicted.item() #get the integer value
        #return the prediction as JSON
        return jsonify({'prediction': prediction})
