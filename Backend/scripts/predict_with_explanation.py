import pandas as pd
import pickle
import os
import json
import google.generativeai as genai

from fetch_player_data import get_player_data
from build_player_features import build_all_features


def load_model(prop_type: str = 'points'):
    # Try multiple possible paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    possible_paths = [
        os.path.join(script_dir, '..', 'models', f'{prop_type}_model_for_2025_26.pkl'),
        os.path.join(script_dir, 'models', f'{prop_type}_model_for_2025_26.pkl'),
        f'../models/{prop_type}_model_for_2025_26.pkl',
        f'models/{prop_type}_model_for_2025_26.pkl',
    ]
    
    model_path = None
    for path in possible_paths:
        abs_path = os.path.abspath(path)
        if os.path.exists(abs_path):
            model_path = abs_path
            break
    
    if model_path is None:
        models_dir = os.path.join(script_dir, '..', 'models')
        if os.path.exists(models_dir):
            available = os.listdir(models_dir)
            raise FileNotFoundError(
                f"Model not found for '{prop_type}'.\n"
                f"Available models: {available}\n"
                f"Please train the model first."
            )
        else:
            raise FileNotFoundError(f"Models directory not found at: {models_dir}")
    
    print(f"✓ Loading model from: {model_path}")
    
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    
    return model_data['model'], model_data['feature_names']


def get_h2h_games(df: pd.DataFrame, prop_type: str, opponent: str, limit: int = 10):
    """Extract head-to-head games against specific opponent"""
    if df is None or len(df) == 0 or not opponent or opponent == 'Unknown':
        return []
    
    h2h_games = df[df['opponent_team'] == opponent].copy()
    
    if len(h2h_games) == 0:
        return []
    
    h2h_values = h2h_games[prop_type].tail(limit).tolist()
    
    return h2h_values


def predict_stat(player_id: str, prop_type: str = 'points', season: str = '2024-25', prop_line: float = None):
    try:
        # Load model
        model, feature_names = load_model(prop_type)
        print(f"✓ Model expects {len(feature_names)} features: {feature_names}")
        
        # Get player data and build features
        df = get_player_data(player_id, season=season)
        if df is None or len(df) == 0:
            return None, None
        
        df_features = build_all_features(df, prop_type=prop_type)
        print(f"✓ Features built, {len(df_features)} games processed")
        
        # Get latest game features
        latest = df_features.iloc[-1]
        
        # Build feature dictionary with proper NaN handling
        feature_values = {}
        nan_features = []
        missing_features = []
        
        for col in feature_names:
            if col in latest.index:
                val = latest[col]
                if pd.isna(val):
                    nan_features.append(col)
                    # Use median from the column if available, otherwise 0
                    if col in df_features.columns:
                        median_val = df_features[col].median()
                        feature_values[col] = float(median_val) if pd.notna(median_val) else 0.0
                    else:
                        feature_values[col] = 0.0
                else:
                    feature_values[col] = float(val)
            else:
                missing_features.append(col)
                feature_values[col] = 0.0
        
        if missing_features:
            print(f"❌ MISSING FEATURES (filled with 0): {missing_features}")
        if nan_features:
            print(f"⚠️ NaN values filled with median: {nan_features}")
        
        print(f"✓ Providing {len(feature_values)} features")
        print(f"  Features: {list(feature_values.keys())}")
        
        X = pd.DataFrame([feature_values])
        
        # Make prediction
        prediction = model.predict(X)[0]
        print(f"✓ Prediction: {prediction:.2f} {prop_type}")
        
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
        
    except Exception as e:
        print(f"❌ Error in predict_stat: {str(e)}")
        import traceback
        traceback.print_exc()
        raise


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
    
    recommendation = "OVER" if prediction > prop_line else "UNDER"
    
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
        
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash-exp:generateContent?key={api_key}"
        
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
    try:
        print(f"\n{'='*60}")
        print(f"ANALYZING: {player_name} - {prop_type.upper()} {prop_line}")
        print('='*60)
        
        print("\n1. Fetching player data and generating prediction...")
        prediction, context = predict_stat(player_id, prop_type, prop_line=prop_line)
        
        if prediction is None:
            return {
                'success': False,
                'error': 'Could not fetch player data or make prediction'
            }
        
        prediction = float(prediction)
        recommendation = "OVER" if prediction > prop_line else "UNDER"
        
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
        
        # Calculate averages
        last_5_avg = sum(context['last_5_games']) / len(context['last_5_games']) if context['last_5_games'] else 0.0
        last_10_avg = sum(context['last_10_games']) / len(context['last_10_games']) if context['last_10_games'] else 0.0
        
        result = {
            'success': True,
            'player_name': str(player_name),
            'prop_type': str(prop_type),
            'prop_line': float(prop_line),
            'prediction': str(recommendation),
            'confidence': float(abs(prediction - prop_line) / prop_line) if prop_line > 0 else 0.5,
            'predicted_value': round(float(prediction), 1),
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
        
    except Exception as e:
        print(f"❌ Error in get_prediction_with_explanation: {str(e)}")
        import traceback
        traceback.print_exc()
        return {
            'success': False,
            'error': str(e)
        }


def main():
    print("="*60)
    print("NBA PLAYER PROPS - PREDICTION & ANALYSIS")
    print("="*60)
    
    import os
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, "nba_active_players_2025_26.csv")
    
    try:
        players_df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"✗ Could not find CSV at: {csv_path}")
        return
    
    player_name = input("\nEnter player name: ").strip()
    player_row = players_df[players_df['full_name'].str.lower() == player_name.lower()]
    
    if player_row.empty:
        print(f"Player '{player_name}' not found!")
        return
    
    player_id = str(player_row.iloc[0]['id'])
    
    prop_type = input("Prop type (points/assists/rebounds/steals/blocks/turnovers): ").lower()
    if prop_type not in ['points', 'assists', 'rebounds', 'steals', 'blocks', 'turnovers']:
        print("Invalid prop type!")
        return
    
    prop_line = float(input(f"What's the line for {prop_type}? (e.g., 25.5): "))
    
    api_key = os.getenv('GOOGLE_API_KEY')
    if not api_key:
        print("\nNote: Set GOOGLE_API_KEY in .env file for AI explanations")
    
    result = get_prediction_with_explanation(
        player_name, player_id, prop_type, prop_line, api_key
    )
    
    if not result['success']:
        print(f"\n✗ Error: {result['error']}")
        return
    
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