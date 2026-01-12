import pandas as pd
import pickle
import os
import json
import google.generativeai as genai

from fetch_player_data import get_player_data
from build_player_features import build_all_features


def load_model(prop_type: str = 'points'):
    model_path = f'../models/{prop_type}_model_for_2025_26.pkl'
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}. Train it first!")
    
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    
    return model_data['model'], model_data['feature_names']


def get_h2h_games(df: pd.DataFrame, prop_type: str, opponent: str, limit: int = 10):
    """Extract head-to-head games against specific opponent"""
    if df is None or len(df) == 0 or not opponent or opponent == 'Unknown':
        return []
    
    # Filter games against this opponent
    h2h_games = df[df['opponent_team'] == opponent].copy()
    
    if len(h2h_games) == 0:
        return []
    
    # Get the stat values (most recent games first)
    h2h_values = h2h_games[prop_type].tail(limit).tolist()
    
    return h2h_values


def predict_stat(player_id: str, prop_type: str = 'points', season: str = '2024-25', prop_line: float = None):
    # Load model
    model, feature_names = load_model(prop_type)
    
    # Get player data and build features
    df = get_player_data(player_id, season=season)
    if df is None or len(df) == 0:
        return None, None
    
    df_features = build_all_features(df, prop_type=prop_type)
    
    # Get latest game features
    latest = df_features.iloc[-1]
    
    # Prepare feature vector
    X = pd.DataFrame([latest[feature_names]], columns=feature_names)
    
    # Make prediction
    prediction = model.predict(X)[0]
    
    # Get last 10 games actual stats
    last_10_games = df_features[prop_type].tail(10).tolist()
    last_5_games = last_10_games[-5:] if len(last_10_games) >= 5 else last_10_games
    
    # Get head-to-head games
    opponent = str(latest.get('opponent_team', 'Unknown'))
    h2h_games = get_h2h_games(df_features, prop_type, opponent, limit=10)
    h2h_avg = sum(h2h_games) / len(h2h_games) if h2h_games else 0.0
    
    # Calculate hit rate if prop_line is provided
    hit_rate = None
    if prop_line is not None and len(last_10_games) > 0:
        hits = sum(1 for game in last_10_games if game >= prop_line)
        hit_rate = hits / len(last_10_games)
    
    # Collect relevant context - CONVERT ALL TO NATIVE PYTHON TYPES
    context = {
        'prediction': float(prediction),
        'recent_avg_5': float(latest.get(f'avg_{prop_type}_last_5', 0)) if pd.notna(latest.get(f'avg_{prop_type}_last_5', 0)) else 0.0,
        'recent_avg_10': float(latest.get(f'avg_{prop_type}_last_10', 0)) if pd.notna(latest.get(f'avg_{prop_type}_last_10', 0)) else 0.0,
        'std_5': float(latest.get(f'std_{prop_type}_last_5', 0)) if pd.notna(latest.get(f'std_{prop_type}_last_5', 0)) else 0.0,
        'vs_opponent': float(latest.get(f'avg_{prop_type}_vs_opp_last_4', 0)) if pd.notna(latest.get(f'avg_{prop_type}_vs_opp_last_4', 0)) else 0.0,
        'per_min': float(latest.get(f'{prop_type}_per_min', 0)) if pd.notna(latest.get(f'{prop_type}_per_min', 0)) else 0.0,
        'minutes_avg': float(latest.get('avg_minutes_last_5', 0)) if pd.notna(latest.get('avg_minutes_last_5', 0)) else 0.0,
        'opponent': opponent,
        'last_5_games': [float(x) if pd.notna(x) else 0.0 for x in last_5_games],
        'last_10_games': [float(x) if pd.notna(x) else 0.0 for x in last_10_games],
        'h2h_games': [float(x) if pd.notna(x) else 0.0 for x in h2h_games],
        'h2h_avg': float(h2h_avg),
        'hit_rate': float(hit_rate) if hit_rate is not None else None
    }
    
    return prediction, context


def generate_explanation(
    player_name: str,
    prop_type: str,
    prop_line: float,
    prediction: float,
    context: dict,
    api_key: str = None
):
    if not api_key:
        return "No API key provided. Set GOOGLE_API_KEY in .env file."
    
    # Determine recommendation
    recommendation = "OVER" if prediction > prop_line else "UNDER"
    
    # Create prompt for Gemini
    prompt = f"""You are an NBA betting analyst. Analyze this player prop prediction and provide a clear, concise explanation.

Player: {player_name}
Prop: {prop_type.upper()}
Line: {prop_line}
Model Prediction: {prediction:.1f}
Recommendation: {recommendation} {prop_line}

Context:
- Last 5 games average: {context['recent_avg_5']:.1f}
- Last 10 games average: {context['recent_avg_10']:.1f}
- Standard deviation (last 5): {context['std_5']:.1f}
- vs {context['opponent']} (last matchups): {context['h2h_avg']:.1f}
- Per minute rate: {context['per_min']:.2f}
- Recent games: {context['last_5_games']}
- Hit rate over {prop_line}: {context.get('hit_rate', 0)*100:.0f}%

Provide a brief analysis (3-4 sentences) that:
1. States the recommendation clearly
2. Explains the key factors (recent form, matchup history, consistency)
3. Mentions any concerns or caveats
4. Gives a confidence level (Low/Medium/High)

Keep it conversational and useful for someone making a betting decision."""

    try:
        import requests
        
        # Use gemini-2.5-flash (newest stable model from your list)
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
        
        headers = {'Content-Type': 'application/json'}
        
        data = {
            "contents": [{
                "parts": [{"text": prompt}]
            }]
        }
        
        response = requests.post(url, headers=headers, json=data, timeout=15)
        response.raise_for_status()
        
        result = response.json()
        explanation = result['candidates'][0]['content']['parts'][0]['text']
        
        return explanation
    
    except Exception as e:
        # Fallback to rule-based explanation
        diff = abs(prediction - prop_line)
        confidence = "High" if diff > 3 else "Medium" if diff > 1.5 else "Low"
        
        avg_recent = context['recent_avg_5']
        consistency = "consistent" if context['std_5'] < 3 else "inconsistent"
        
        return f"""**{recommendation} {prop_line}** - {confidence} Confidence

The model predicts {prediction:.1f} {prop_type}, which is {diff:.1f} {'above' if prediction > prop_line else 'below'} the line. 

{player_name} has been averaging {avg_recent:.1f} {prop_type} over the last 5 games with {consistency} performance (std dev: {context['std_5']:.1f}). Against this opponent, they've averaged {context['h2h_avg']:.1f} {prop_type} in recent matchups.

This appears to be a {confidence.lower()} confidence play based on recent form and matchup data."""


def get_prediction_with_explanation(
    player_name: str,
    player_id: str,
    prop_type: str,
    prop_line: float,
    api_key: str = None
):
    print(f"\n{'='*60}")
    print(f"ANALYZING: {player_name} - {prop_type.upper()} {prop_line}")
    print('='*60)
    
    # Get prediction (now passing prop_line for hit rate calculation)
    print("\n1. Fetching player data and generating prediction...")
    prediction, context = predict_stat(player_id, prop_type, prop_line=prop_line)
    
    if prediction is None:
        return {
            'success': False,
            'error': 'Could not fetch player data or make prediction'
        }
    
    # Convert prediction to native Python float
    prediction = float(prediction)
    
    recommendation = "OVER" if prediction > prop_line else "UNDER"
    
    print(f"✓ Model predicts: {prediction:.1f} {prop_type}")
    print(f"✓ Recommendation: {recommendation} {prop_line}")
    
    # Generate explanation
    explanation = None
    if api_key:
        print("\n2. Generating AI explanation with Google Gemini...")
        explanation = generate_explanation(
            player_name, prop_type, prop_line, prediction, context, api_key
        )
        print("✓ Explanation generated")
    else:
        print("\n2. Skipping AI explanation (no API key provided)")
    
    # Calculate averages for last 5 and last 10
    last_5_avg = sum(context['last_5_games']) / len(context['last_5_games']) if context['last_5_games'] else 0.0
    last_10_avg = sum(context['last_10_games']) / len(context['last_10_games']) if context['last_10_games'] else 0.0
    
    # Ensure ALL values are native Python types
    result = {
        'success': True,
        'player_name': str(player_name),
        'prop_type': str(prop_type),
        'prop_line': float(prop_line),
        'prediction': str(recommendation),  # "OVER" or "UNDER"
        'confidence': float(abs(prediction - prop_line) / prop_line) if prop_line > 0 else 0.5,  # Normalized confidence
        'predicted_value': round(float(prediction), 1),  # Actual predicted number
        'recent_games': {
            'last_5': [float(x) for x in context['last_5_games']],
            'last_5_avg': float(last_5_avg),
            'last_10': [float(x) for x in context['last_10_games']],
            'last_10_avg': float(last_10_avg),
            'h2h': [float(x) for x in context['h2h_games']],
            'h2h_avg': float(context['h2h_avg']),
            'hit_rate': float(context['hit_rate']) if context['hit_rate'] is not None else None
        },
        'context': {
            'prediction': float(context['prediction']),
            'recent_avg_5': float(context['recent_avg_5']),
            'recent_avg_10': float(context['recent_avg_10']),
            'std_5': float(context['std_5']),
            'vs_opponent': float(context['vs_opponent']),
            'per_min': float(context['per_min']),
            'minutes_avg': float(context['minutes_avg']),
            'opponent': str(context['opponent'])
        },
        'explanation': str(explanation) if explanation else None
    }
    
    return result


def main():
    """
    Interactive prediction tool with Google Gemini
    """
    print("="*60)
    print("NBA PLAYER PROPS - PREDICTION & ANALYSIS")
    print("="*60)
    
    # Load players
    import os
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, "nba_active_players_2025_26.csv")
    
    try:
        players_df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"✗ Could not find CSV at: {csv_path}")
        return
    
    # Get user input
    player_name = input("\nEnter player name: ").strip()
    player_row = players_df[players_df['full_name'].str.lower() == player_name.lower()]
    
    if player_row.empty:
        print(f"Player '{player_name}' not found!")
        return
    
    player_id = str(player_row.iloc[0]['id'])
    
    prop_type = input("Prop type (points/assists/rebounds): ").lower()
    if prop_type not in ['points', 'assists', 'rebounds']:
        print("Invalid prop type!")
        return
    
    prop_line = float(input(f"What's the line for {prop_type}? (e.g., 25.5): "))
    
    # Get API key from environment
    api_key = os.getenv('GOOGLE_API_KEY')
    if not api_key:
        print("\nNote: Set GOOGLE_API_KEY in .env file for AI explanations")
    
    # Get prediction and explanation
    result = get_prediction_with_explanation(
        player_name, player_id, prop_type, prop_line, api_key
    )
    
    if not result['success']:
        print(f"\n✗ Error: {result['error']}")
        return
    
    # Display results
    print("\n" + "="*60)
    print("PREDICTION RESULTS")
    print("="*60)
    print(f"\nPlayer: {result['player_name']}")
    print(f"Prop: {result['prop_type'].upper()} {result['prop_line']}")
    print(f"\nPrediction: {result['predicted_value']} {result['prop_type']}")
    print(f"Recommendation: {result['prediction']} {result['prop_line']}")
    print(f"Confidence: {result['confidence']:.1%}")
    
    if result['explanation']:
        print(f"\n--- AI ANALYSIS (Powered by Google Gemini) ---")
        print(result['explanation'])
    
    print("\n" + "="*60)


if __name__ == "__main__":
    main()