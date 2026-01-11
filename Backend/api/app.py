from flask import Flask
from flask_cors import CORS
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Create Flask app
app = Flask(__name__)

# Enable CORS for ALL origins (for local development)
CORS(app, resources={
    r"/api/*": {
        "origins": "*",  # Allow all origins for local development
        "methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["Content-Type"]
    }
})

# Configuration
app.config['JSON_SORT_KEYS'] = False
app.config['GOOGLE_API_KEY'] = os.getenv('GOOGLE_API_KEY')

# Health check endpoint
@app.route('/api/health', methods=['GET'])
def health_check():
    return {
        'status': 'healthy',
        'message': 'NBA Player Props API is running'
    }