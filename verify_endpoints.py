import sys
import requests
import json
from datetime import datetime, timezone, timedelta

base = sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8000'

def trim(obj):
    if isinstance(obj, dict):
        return {k: trim(v) for k, v in obj.items() if k not in ('history', 'candles', 'items')}
    elif isinstance(obj, list):
        return [trim(x) for x in obj[:3]] if len(obj) > 3 else [trim(x) for x in obj]
    return obj

print(f'--- Running verification against base URL: {base} ---')

print('--- GET /v1/health ---')
r = requests.get(f'{base}/v1/health')
print(r.status_code, json.dumps(r.json(), indent=2))

print('--- GET /v1/market/ticker ---')
r = requests.get(f'{base}/v1/market/ticker')
print(r.status_code)
ticker_json = r.json()
print(json.dumps(trim(ticker_json), indent=2))

print('--- GET /v1/prediction/bitcoin horizons ---')
horizons = ['1h', '24h', '7d', '30d']
pred_results = {}
for h in horizons:
    r = requests.get(f'{base}/v1/prediction/bitcoin?horizon={h}')
    print(f'horizon={h} status={r.status_code}')
    data = r.json()
    pred_results[h] = data
    print(f'  model: {data.get("model")} | beats_naive: {data.get("beats_naive")} | current_price: {data.get("current_price")} | last_close: {data.get("last_close")} | candle_timestamp: {data.get("candle_timestamp")}')
    print(json.dumps(trim(data), indent=2))

print('--- GET /v1/prediction/market ---')
r = requests.get(f'{base}/v1/prediction/market')
print(r.status_code)
print(json.dumps(trim(r.json()), indent=2))

print('--- GET /v1/ai/analysis ---')
r = requests.get(f'{base}/v1/ai/analysis')
print(r.status_code)
print(json.dumps(trim(r.json()), indent=2))

print('--- POST /v1/ai/chat (BTC price) ---')
r = requests.post(f'{base}/v1/ai/chat', json={'message': 'What is the BTC price?'})
print(r.status_code, json.dumps(r.json(), indent=2))

print('--- POST /v1/ai/chat (Should I buy bitcoin?) ---')
r = requests.post(f'{base}/v1/ai/chat', json={'message': 'Should I buy bitcoin?'})
print(r.status_code, json.dumps(r.json(), indent=2))

print('--- POST /v1/ai/chat (501 chars -> 422) ---')
r = requests.post(f'{base}/v1/ai/chat', json={'message': 'A' * 501})
print(r.status_code, json.dumps(r.json(), indent=2))

print('--- GET /v1/risk ---')
r = requests.get(f'{base}/v1/risk')
print(r.status_code)
print(json.dumps(trim(r.json()), indent=2))

print('--- GET /v1/prediction/bitcoin?horizon=1d (expect 422) ---')
r = requests.get(f'{base}/v1/prediction/bitcoin?horizon=1d')
print(r.status_code, json.dumps(r.json(), indent=2))

print('--- CONSISTENCY CHECKS ---')
btc_price = ticker_json.get('btc', {}).get('price')
curr_price_24h = pred_results.get('24h', {}).get('current_price')
if btc_price and curr_price_24h:
    diff_pct = abs(btc_price - curr_price_24h) / btc_price * 100
    print(f'1. Ticker btc.price ({btc_price}) vs 24h current_price ({curr_price_24h}): diff={diff_pct:.3f}% (within 1%? {"PASS" if diff_pct <= 1.0 else "FAIL"})')

bn = requests.get('https://data-api.binance.vision/api/v3/klines?symbol=BTCUSDT&interval=1d&limit=5').json()
latest_closed_close = float(bn[-2][4])
last_close_24h = pred_results.get('24h', {}).get('last_close')
match_close = (latest_closed_close == last_close_24h)
print(f'2. Binance last closed daily close: {latest_closed_close} | Model last_close: {last_close_24h} | Match? {"PASS" if match_close else "FAIL"}')

yesterday_str = (datetime.now(timezone.utc) - timedelta(days=1)).strftime('%Y-%m-%d')
candle_ts = pred_results.get('24h', {}).get('candle_timestamp')
match_ts = (candle_ts == yesterday_str)
print(f'3. Expected yesterday UTC date: {yesterday_str} | candle_timestamp: {candle_ts} | Match? {"PASS" if match_ts else "FAIL"}')

# Check mock data values (52000, 2025 dates, 50849)
all_json_str = json.dumps(pred_results)
has_mock = any(m in all_json_str for m in ['52000', '50849', '2025-'])
print(f'4. Any mock data values (52000, 50849, 2025 dates)? {"FAIL (found mock data)" if has_mock else "PASS (no mock data found)"}')
