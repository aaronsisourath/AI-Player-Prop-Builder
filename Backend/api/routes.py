from flask import request, jsonify
import sys
import os
import pandas as pd

# Add parent directories to path
current_dir = os.path.dirname(os.path.abspath(__file__))
backend_dir = os.path.dirname(current_dir)
project_dir = os.path.dirname(backend_dir)
sys.path.insert(0, backend_dir)
sys.path.insert(0, project_dir)

from Backend.api.app import app

# Import prediction function with proper path handling
scripts_dir = os.path.join(backend_dir, 'scripts')
sys.path.insert(0, scripts_dir)

from predict_with_explanation import get_prediction_with_explanation

# Load players data once at startup
def load_players_csv():
    """Load players CSV with proper path resolution"""
    # Try multiple possible locations
    possible_paths = [
        os.path.join(backend_dir, 'scripts', 'nba_active_players_2025_26.csv'),
        os.path.join(project_dir, 'Backend', 'scripts', 'nba_active_players_2025_26.csv'),
        os.path.join(scripts_dir, 'nba_active_players_2025_26.csv'),
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            print(f"✓ Found players CSV at: {path}")
            return pd.read_csv(path), path
    
    print(f"✗ Could not find players CSV. Tried:")
    for path in possible_paths:
        print(f"  - {path}")
    return None, None

PLAYERS_DF, PLAYERS_CSV_PATH = load_players_csv()


@app.route('/api/players/search', methods=['GET'])
def search_players():
    if PLAYERS_DF is None:
        return jsonify({'error': 'Players database not loaded'}), 500
    
    query = request.args.get('q', '').strip().lower()
    
    if not query:
        return jsonify({'error': 'Query parameter "q" is required'}), 400
    
    if len(query) < 2:
        return jsonify({'error': 'Query must be at least 2 characters'}), 400
    
    # Search players
    matches = PLAYERS_DF[
        PLAYERS_DF['full_name'].str.lower().str.contains(query, na=False)
    ]
    
    # Format results
    results = []
    for _, row in matches.head(10).iterrows():
        results.append({
            'id': str(row['id']),
            'name': row['full_name'],
            'team': row.get('team_abbreviation', 'N/A') if pd.notna(row.get('team_abbreviation')) else 'N/A'
        })
    
    return jsonify({
        'success': True,
        'count': len(results),
        'players': results
    })


@app.route('/api/players/<player_id>', methods=['GET'])
def get_player(player_id):
    if PLAYERS_DF is None:
        return jsonify({'error': 'Players database not loaded'}), 500
    
    player = PLAYERS_DF[PLAYERS_DF['id'].astype(str) == player_id]
    
    if player.empty:
        return jsonify({'error': 'Player not found'}), 404
    
    player_data = player.iloc[0]
    
    return jsonify({
        'success': True,
        'player': {
            'id': str(player_data['id']),
            'name': player_data['full_name'],
            'team': player_data.get('team_abbreviation', 'N/A') if pd.notna(player_data.get('team_abbreviation')) else 'N/A'
        }
    })


@app.route('/api/predict', methods=['POST'])
def predict_prop():
    """
    Make a prediction for a player prop
    
    Request body (JSON):
    {
        "player_name": "LeBron James",
        "player_id": "2544",
        "prop_type": "points",
        "prop_line": 25.5
    }
    
    Response:
    {
        "success": true,
        "player_name": "LeBron James",
        "prop_type": "points",
        "prop_line": 25.5,
        "prediction": 27.3,
        "recommendation": "OVER",
        "confidence": 1.8,
        "explanation": "AI-generated explanation...",
        "context": {...}
    }
    """
    try:
        # Parse request
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'Request body is required'}), 400
        
        # Validate required fields
        required_fields = ['player_name', 'player_id', 'prop_type', 'prop_line']
        missing_fields = [field for field in required_fields if field not in data]
        
        if missing_fields:
            return jsonify({
                'error': f'Missing required fields: {", ".join(missing_fields)}'
            }), 400
        
        player_name = data['player_name']
        player_id = str(data['player_id'])
        prop_type = data['prop_type'].lower()
        prop_line = float(data['prop_line'])
        
        # Validate prop type
        if prop_type not in ['points', 'assists', 'rebounds']:
            return jsonify({
                'error': 'prop_type must be one of: points, assists, rebounds'
            }), 400
        
        # Validate prop line
        if prop_line <= 0:
            return jsonify({
                'error': 'prop_line must be greater than 0'
            }), 400
        
        # Get Google API key
        api_key = app.config.get('GOOGLE_API_KEY')
        
        # Make prediction
        result = get_prediction_with_explanation(
            player_name=player_name,
            player_id=player_id,
            prop_type=prop_type,
            prop_line=prop_line,
            api_key=api_key
        )
        
        if not result['success']:
            return jsonify(result), 500
        
        return jsonify(result), 200
    
    except FileNotFoundError as e:
        return jsonify({
            'error': 'Model not found. Please train the model first.',
            'details': str(e)
        }), 500
    
    except ValueError as e:
        return jsonify({
            'error': 'Invalid input value',
            'details': str(e)
        }), 400
    
    except Exception as e:
        import traceback
        print("Error in predict_prop:")
        print(traceback.format_exc())
        return jsonify({
            'error': 'Internal server error',
            'details': str(e)
        }), 500


@app.route('/api/models/status', methods=['GET'])
def models_status():
    """
    Check which models are trained and available
    
    Example: /api/models/status
    """
    models_dir = os.path.join(backend_dir, 'models')
    
    status = {}
    for prop_type in ['points', 'assists', 'rebounds']:
        model_path = os.path.join(models_dir, f'{prop_type}_model.pkl')
        status[prop_type] = os.path.exists(model_path)
    
    all_trained = all(status.values())
    
    return jsonify({
        'success': True,
        'all_models_ready': all_trained,
        'models': status,
        'message': 'All models ready' if all_trained else 'Some models need training'
    })


# Error handlers
@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500