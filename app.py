from flask import Flask, render_template, request, jsonify
import torch
from PIL import Image
import io
from torchvision import transforms
from pathlib import Path
import base64

app = Flask(__name__)

# Define the classes
CLASSES = ['Bulging_Eyes', 'Cataracts', 'Crossed_Eyes', 'Glaucoma', 'Uveitis']

# Define causes and precautions for each eye condition
EYE_CONDITIONS_INFO = {
    'Bulging_Eyes': {
        'causes': [
            "Graves' disease (hyperthyroidism)",  # Fixed: Using double quotes to avoid apostrophe issues
            'Inflammation of tissues behind the eye',
            'Tumor or cancer behind the eye',
            'Infection of the eye socket',
            'Blood vessel abnormalities'
        ],
        'precautions': [
            'Regular thyroid function tests if diagnosed with thyroid disease',
            'Avoid smoking as it can worsen eye protrusion',
            'Use artificial tears to keep eyes lubricated',
            'Wear sunglasses to protect exposed eyes',
            'Get regular eye examinations'
        ]
    },
    'Cataracts': {
        'causes': [
            'Aging',
            'Excessive exposure to ultraviolet light',
            'Diabetes',
            'Smoking',
            'Long-term use of corticosteroid medications'
        ],
        'precautions': [
            'Wear UV-blocking sunglasses',
            'Maintain healthy blood sugar levels if diabetic',
            'Quit smoking',
            'Eat a diet rich in fruits and vegetables',
            'Get regular eye examinations'
        ]
    },
    'Crossed_Eyes': {
        'causes': [
            'Muscle imbalance in the eyes',
            'Farsightedness',
            'Problems with the brain\'s control of eye movements',  # Used backslash to escape apostrophe
            'Genetic factors',
            'Nerve damage'
        ],
        'precautions': [
            'Early detection and treatment is crucial',
            'Vision therapy exercises',
            'Proper lighting when reading',
            'Regular eye examinations',
            'Following prescribed treatments (glasses, patches, etc.)'
        ]
    },
    'Glaucoma': {
        'causes': [
            'Increased intraocular pressure',
            'Poor blood flow to the optic nerve',
            'Family history of glaucoma',
            'Aging',
            'Medical conditions like diabetes or high blood pressure'
        ],
        'precautions': [
            'Regular eye pressure checks',
            'Follow medication regimen as prescribed',
            'Avoid activities that increase eye pressure',
            'Exercise regularly (but avoid head-down positions)',
            'Protect eyes from injury'
        ]
    },
    'Uveitis': {
        'causes': [
            'Autoimmune disorders',
            'Infections (viral, bacterial, fungal, or parasitic)',
            'Eye injuries',
            'Certain cancers',
            'Exposure to toxins'
        ],
        'precautions': [
            'Protect eyes from injuries',
            'Seek immediate medical attention for eye redness and pain',
            'Follow treatment plan for autoimmune conditions',
            'Avoid eye irritants',
            'Regular eye examinations'
        ]
    }
}

# Define transforms for data preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Load the model
class ImageClassifier(torch.nn.Module): 
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Sequential(
            torch.nn.Conv2d(3, 32, (3,3)),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(32, 64, (3,3)),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(64, 128, (3,3)),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
            torch.nn.Flatten(),
            torch.nn.Dropout(0.5),
            torch.nn.Linear(128 * 26 * 26, 512),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.5),
            torch.nn.Linear(512, len(CLASSES))
        )

    def forward(self, x):
        return self.model(x)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = ImageClassifier().to(device)
model.load_state_dict(torch.load('models/eye_condition_classifier.pt', map_location=device))
model.eval()

def predict_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes))
    img_tensor = transform(img).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(img_tensor)
        _, predicted = torch.max(outputs, 1)
        prediction = CLASSES[predicted.item()]
        
        # Get condition info
        condition_info = EYE_CONDITIONS_INFO.get(prediction, {
            'causes': ['Information not available'],
            'precautions': ['Information not available']
        })
        
        return {
            'prediction': prediction,
            'causes': condition_info['causes'],
            'precautions': condition_info['precautions']
        }

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    
    image = request.files['image'].read()
    
    try:
        result = predict_image(image)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)