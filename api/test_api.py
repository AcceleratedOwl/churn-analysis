"""
Test script for Flask API.

Tests all endpoints to verify API functionality.
"""

import requests
import json

BASE_URL = 'http://localhost:5000'


def test_health():
    """Test health endpoint."""
    print("[TEST] Testing /health endpoint...")
    try:
        response = requests.get(f'{BASE_URL}/health')
        print(f"  Status Code: {response.status_code}")
        print(f"  Response: {json.dumps(response.json(), indent=2)}")
        if response.status_code == 200:
            print("  [SUCCESS] Health check passed")
            return True
        else:
            print("  [ERROR] Health check failed")
            return False
    except Exception as e:
        print(f"  [ERROR] Health check failed: {e}")
        return False


def test_features():
    """Test features endpoint."""
    print("\n[TEST] Testing /features endpoint...")
    try:
        response = requests.get(f'{BASE_URL}/features')
        print(f"  Status Code: {response.status_code}")
        data = response.json()
        print(f"  Feature Count: {data['count']}")
        print(f"  First 5 Features: {data['features'][:5]}")
        if response.status_code == 200:
            print("  [SUCCESS] Features endpoint works")
            return True, data['features']
        else:
            print("  [ERROR] Features endpoint failed")
            return False, []
    except Exception as e:
        print(f"  [ERROR] Features endpoint failed: {e}")
        return False, []


def test_predict(feature_names):
    """Test predict endpoint."""
    print("\n[TEST] Testing /predict endpoint...")
    
    # Create sample feature vector (zeros for testing)
    sample_features = [0.0] * len(feature_names)
    
    # Set some example values
    if len(sample_features) > 0:
        sample_features[0] = 12.0  # tenure
        sample_features[1] = 65.0  # MonthlyCharges
    
    payload = {
        'features': sample_features
    }
    
    try:
        response = requests.post(
            f'{BASE_URL}/predict',
            json=payload,
            headers={'Content-Type': 'application/json'}
        )
        print(f"  Status Code: {response.status_code}")
        print(f"  Response: {json.dumps(response.json(), indent=2)}")
        if response.status_code == 200:
            print("  [SUCCESS] Prediction endpoint works")
            return True
        else:
            print("  [ERROR] Prediction endpoint failed")
            return False
    except Exception as e:
        print(f"  [ERROR] Prediction endpoint failed: {e}")
        return False


def test_invalid_input():
    """Test error handling with invalid input."""
    print("\n[TEST] Testing error handling...")
    
    # Test with wrong number of features
    payload = {
        'features': [1, 2, 3]  # Wrong length
    }
    
    try:
        response = requests.post(
            f'{BASE_URL}/predict',
            json=payload,
            headers={'Content-Type': 'application/json'}
        )
        print(f"  Status Code: {response.status_code}")
        print(f"  Response: {json.dumps(response.json(), indent=2)}")
        if response.status_code == 400:
            print("  [SUCCESS] Error handling works correctly")
            return True
        else:
            print("  [WARNING] Unexpected status code")
            return False
    except Exception as e:
        print(f"  [ERROR] Error handling test failed: {e}")
        return False


def main():
    """Run all tests."""
    print("="*60)
    print("FLASK API TEST SUITE")
    print("="*60)
    print("\n[INFO] Make sure the API is running: python api/app.py")
    print("[INFO] Press Enter to continue or Ctrl+C to cancel...")
    
    try:
        input()
    except KeyboardInterrupt:
        print("\n[INFO] Tests cancelled")
        return
    
    results = []
    
    # Test health
    results.append(('Health Check', test_health()))
    
    # Test features
    success, feature_names = test_features()
    results.append(('Features Endpoint', success))
    
    # Test predict (if features endpoint worked)
    if success and feature_names:
        results.append(('Predict Endpoint', test_predict(feature_names)))
        results.append(('Error Handling', test_invalid_input()))
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    for test_name, passed in results:
        status = "[SUCCESS]" if passed else "[FAILED]"
        print(f"{status} {test_name}")
    
    all_passed = all(result[1] for result in results)
    if all_passed:
        print("\n[SUCCESS] All tests passed!")
    else:
        print("\n[WARNING] Some tests failed")


if __name__ == '__main__':
    main()

