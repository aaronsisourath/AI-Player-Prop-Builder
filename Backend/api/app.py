from flask import Flask
from flask_cors import CORS
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Create Flask app
app = Flask(__name__)

# Enable CORS for frontend access
CORS(app, resources={
    r"/api/*": {
        "origins": ["http://localhost:3000", "http://localhost:5173"],  # React/Vite default ports
        "methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["Content-Type"]
    }
})

# Configuration
app.config['JSON_SORT_KEYS'] = False
app.config['GOOGLE_API_KEY'] = os.getenv('GOOGLE_API_KEY')

# Import routes
from Backend.api.routes import *

# Health check endpoint
@app.route('/api/health', methods=['GET'])
def health_check():
    return {
        'status': 'healthy',
        'message': 'NBA Player Props API is running'
    }

if __name__ == '__main__':
    print("="*60)
    print("NBA PLAYER PROPS API")
    print("="*60)
    print("API running on: http://localhost:5000")
    print("Health check: http://localhost:5000/api/health")
    print("="*60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)