#!/bin/bash
# MobileSAM API Test Runner
# Usage: ./run_tests.sh [api_url]

set -e

API_URL="${1:-http://localhost:8000}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

echo "=========================================="
echo "MobileSAM API Test Suite"
echo "=========================================="
echo "API URL: $API_URL"
echo ""

# Wait for API to be ready
echo "Waiting for API to be ready..."
MAX_RETRIES=30
RETRY_COUNT=0

while [ $RETRY_COUNT -lt $MAX_RETRIES ]; do
    if curl -s "$API_URL/health" > /dev/null 2>&1; then
        echo "API is ready!"
        break
    fi
    echo "  Retry $((RETRY_COUNT + 1))/$MAX_RETRIES..."
    sleep 2
    RETRY_COUNT=$((RETRY_COUNT + 1))
done

if [ $RETRY_COUNT -eq $MAX_RETRIES ]; then
    echo "ERROR: API did not become ready in time"
    exit 1
fi

# Check health
echo ""
echo "--- Health Check ---"
curl -s "$API_URL/health" | python3 -m json.tool

# Run pytest
echo ""
echo "--- Running Tests ---"
export API_BASE_URL="$API_URL"

cd "$PROJECT_DIR"
python3 -m pytest tests/test_api.py -v --tb=short

echo ""
echo "=========================================="
echo "All tests completed!"
echo "=========================================="
