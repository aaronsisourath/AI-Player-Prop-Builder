import pandas as pd
import pickle
import os
import json
import google.generativeai as genai

from fetch_player_data import get_player_data
from build_player_features import build_all_features


def load_model(prop_type: str = 'points'):
    model_path = f'../models/{prop_type}_model.pkl'
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}. Train it first!")
    
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    
    return model_data['model'], model_data['feature_names']


def predict_stat(player_id: str, prop_type: str = 'points', season: str = '2024-25'):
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
    
    # Collect relevant context
    context = {
        'prediction': float(prediction),
        'recent_avg_5': float(latest.get(f'avg_{prop_type}_last_5', 0)),
        'recent_avg_10': float(latest.get(f'avg_{prop_type}_last_10', 0)),
        'std_5': float(latest.get(f'std_{prop_type}_last_5', 0)),
        'vs_opponent': float(latest.get(f'avg_{prop_type}_vs_opp_last_4', 0)),
        'per_min': float(latest.get(f'{prop_type}_per_min', 0)),
        'minutes_avg': float(latest.get('avg_minutes_last_5', 0)),
        'opponent': latest.get('opponent_team', 'Unknown'),
        'last_5_games': df_features[prop_type].tail(5).tolist()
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
    
    # Configure Gemini
    genai.configure(api_key=api_key)
    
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
- vs {context['opponent']} (last 4 games): {context['vs_opponent']:.1f}
- Per minute rate: {context['per_min']:.2f}
- Recent games: {context['last_5_games']}

Provide a brief analysis (3-4 sentences) that:
1. States the recommendation clearly
2. Explains the key factors (recent form, matchup history, consistency)
3. Mentions any concerns or caveats
4. Gives a confidence level (Low/Medium/High)

Keep it conversational and useful for someone making a betting decision."""

    try:
        # Use Gemini Flash (free tier)
        model = genai.GenerativeModel('gemini-1.5-flash')
        response = model.generate_content(prompt)
        
        explanation = response.text
        return explanation
    
    except Exception as e:
        return f"Could not generate explanation: {str(e)}"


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
    
    # Get prediction
    print("\n1. Fetching player data and generating prediction...")
    prediction, context = predict_stat(player_id, prop_type)
    
    if prediction is None:
        return {
            'success': False,
            'error': 'Could not fetch player data or make prediction'
        }
    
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
    
    result = {
        'success': True,
        'player_name': player_name,
        'prop_type': prop_type,
        'prop_line': prop_line,
        'prediction': round(prediction, 1),
        'recommendation': recommendation,
        'confidence': abs(prediction - prop_line),
        'context': context,
        'explanation': explanation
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
    print(f"\nPrediction: {result['prediction']} {result['prop_type']}")
    print(f"Recommendation: {result['recommendation']} {result['prop_line']}")
    print(f"Difference: {result['confidence']:.1f}")
    
    if result['explanation']:
        print(f"\n--- AI ANALYSIS (Powered by Google Gemini) ---")
        print(result['explanation'])
    
    print("\n" + "="*60)


if __name__ == "__main__":
    main()