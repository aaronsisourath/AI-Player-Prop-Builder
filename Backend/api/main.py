from app import app
import routes  # This imports and registers all routes

if __name__ == '__main__':
    print("="*60)
    print("NBA PLAYER PROPS API")
    print("="*60)
    print("API running on: http://localhost:5001")
    print("Health check: http://localhost:5001/api/health")
    print("="*60)
    print(f"\nAll registered routes (total: {len(list(app.url_map.iter_rules()))}):")
    for rule in app.url_map.iter_rules():
        if rule.endpoint != 'static':
            print(f"  {list(rule.methods - {'HEAD', 'OPTIONS'})} {rule.rule}")
    print("="*60)
    
    app.run(debug=False, host='0.0.0.0', port=5001)