import 'dart:convert';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart' show rootBundle;
import 'package:http/http.dart' as http;
import 'package:shared_preferences/shared_preferences.dart';
import 'api_config.dart';
import 'utils/format.dart';

void main() => runApp(const MyApp());

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) => MaterialApp(
        title: 'CryptoIntel',
        debugShowCheckedModeBanner: false,
        theme: ThemeData(
          colorScheme: ColorScheme.fromSeed(
            seedColor: const Color(0xFF7C5CFF),
            brightness: Brightness.dark,
          ),
          scaffoldBackgroundColor: const Color(0xFF0E1228),
        ),
        home: const Home(),
      );
}

class Home extends StatefulWidget {
  const Home({super.key});

  @override
  State<Home> createState() => _HomeState();
}

class _HomeState extends State<Home> {
  int tab = 0;

  @override
  void initState() {
    super.initState();
    _warmupServer();
  }

  Future<void> _warmupServer() async {
    try {
      http.get(Uri.parse('$apiBaseUrl/v1/health')).timeout(const Duration(seconds: 5));
    } catch (_) {}

    try {
      final prefs = await SharedPreferences.getInstance();
      final paths = [
        '/v1/market/ticker',
        '/v1/prediction/bitcoin?horizon=1h',
        '/v1/prediction/bitcoin?horizon=24h',
        '/v1/prediction/bitcoin?horizon=7d',
        '/v1/prediction/bitcoin?horizon=30d',
        '/v1/prediction/market',
        '/v1/ai/analysis',
        '/v1/risk',
      ];

      for (final path in paths) {
        http.get(
          Uri.parse('$apiBaseUrl$path'),
          headers: const {'Accept': 'application/json'},
        ).timeout(const Duration(seconds: 90)).then((r) {
          if (r.statusCode == 200) {
            final bodyStr = utf8.decode(r.bodyBytes);
            final decoded = jsonDecode(bodyStr);
            if (decoded is Map<String, dynamic> && decoded['status'] != 'preparing') {
              prefs.setString('cache_$path', bodyStr);
              prefs.setString('time_$path', 'Updated: Live');
            }
          }
        }).catchError((_) {});
      }
    } catch (_) {}
  }

  void _showServerDialog() {
    if (!kDebugMode) return;
    final controller = TextEditingController(text: apiBaseUrl);
    showDialog(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Server Configuration'),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            const Text('Enter backend API base URL (e.g. http://127.0.0.1:8001):'),
            const SizedBox(height: 12),
            TextField(
              controller: controller,
              decoration: const InputDecoration(
                labelText: 'Backend API URL',
                border: OutlineInputBorder(),
              ),
            ),
          ],
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(ctx),
            child: const Text('Cancel'),
          ),
          FilledButton(
            onPressed: () {
              userApiBaseUrl.value = controller.text.trim();
              Navigator.pop(ctx);
              setState(() {});
            },
            child: const Text('Save'),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final pages = [
      const MarketTab(),
      const ForecastTab(),
      const AiAnalysisTab(),
      const AiChatTab(),
      const RiskTab(),
    ];

    return Scaffold(
      appBar: AppBar(
        title: const Text('CryptoIntel'),
        actions: [
          if (kDebugMode)
            IconButton(
              icon: const Icon(Icons.settings),
              tooltip: 'Server Settings',
              onPressed: _showServerDialog,
            ),
        ],
      ),
      body: SafeArea(child: pages[tab]),
      bottomNavigationBar: NavigationBar(
        selectedIndex: tab,
        onDestinationSelected: (i) => setState(() => tab = i),
        destinations: const [
          NavigationDestination(icon: Icon(Icons.home), label: 'Market'),
          NavigationDestination(icon: Icon(Icons.trending_up), label: 'Forecast'),
          NavigationDestination(icon: Icon(Icons.psychology), label: 'AI Analysis'),
          NavigationDestination(icon: Icon(Icons.chat), label: 'AI Chat'),
          NavigationDestination(icon: Icon(Icons.warning_amber), label: 'Risk'),
        ],
      ),
    );
  }
}

String _getSeedAssetForPath(String path) {
  if (path.contains('ticker')) return 'assets/seed/ticker.json';
  if (path.contains('horizon=1h')) return 'assets/seed/forecast_1h.json';
  if (path.contains('horizon=24h')) return 'assets/seed/forecast_24h.json';
  if (path.contains('horizon=7d')) return 'assets/seed/forecast_7d.json';
  if (path.contains('horizon=30d')) return 'assets/seed/forecast_30d.json';
  if (path.contains('prediction/market')) return 'assets/seed/market.json';
  if (path.contains('ai/analysis')) return 'assets/seed/analysis.json';
  if (path.contains('risk')) return 'assets/seed/risk.json';
  return 'assets/seed/ticker.json';
}

class EndpointLoader<T> extends StatefulWidget {
  final String path;
  final Future<T> Function(Map<String, dynamic> json) parser;
  final Widget Function(BuildContext context, T data, VoidCallback refresh) builder;

  const EndpointLoader({
    required this.path,
    required this.parser,
    required this.builder,
    super.key,
  });

  @override
  State<EndpointLoader<T>> createState() => _EndpointLoaderState<T>();
}

class _EndpointLoaderState<T> extends State<EndpointLoader<T>> {
  T? _data;
  bool _updating = false;
  bool _hasInitialData = false;
  bool _isOfflineShowingSaved = false;
  bool _isSeedData = false;
  String _timeLabel = '';

  @override
  void initState() {
    super.initState();
    _loadInitialAndRefresh();
  }

  Future<void> _loadInitialAndRefresh() async {
    final prefs = await SharedPreferences.getInstance();
    final cacheKey = 'cache_${widget.path}';
    final timeKey = 'time_${widget.path}';

    String? rawJson = prefs.getString(cacheKey);

    if (rawJson == null) {
      try {
        final seedAsset = _getSeedAssetForPath(widget.path);
        rawJson = await rootBundle.loadString(seedAsset);
        final decodedSeed = jsonDecode(rawJson);
        final seedDate = decodedSeed['updated'] ?? decodedSeed['generated_at'] ?? '2026-12-21';
        final seedLabel = 'Snapshot Seed ($seedDate)';
        prefs.setString(cacheKey, rawJson);
        prefs.setString(timeKey, seedLabel);
        _timeLabel = seedLabel;
        _isSeedData = true;
      } catch (_) {}
    } else {
      final savedTime = prefs.getString(timeKey) ?? '';
      if (savedTime.contains('Snapshot Seed')) {
        _isSeedData = true;
      }
      _timeLabel = savedTime;
    }

    if (rawJson != null) {
      try {
        final decoded = jsonDecode(rawJson);
        if (decoded is Map<String, dynamic>) {
          final parsed = await widget.parser(decoded);
          if (mounted) {
            setState(() {
              _data = parsed;
              _hasInitialData = true;
            });
          }
        }
      } catch (_) {}
    }

    _backgroundRefresh(prefs, cacheKey, timeKey);
  }

  Future<void> _backgroundRefresh(SharedPreferences prefs, String cacheKey, String timeKey) async {
    if (mounted) setState(() => _updating = true);

    int attempt = 0;
    int delaySeconds = 1;
    while (mounted) {
      try {
        final url = '$apiBaseUrl${widget.path}';
        final r = await http.get(
          Uri.parse(url),
          headers: const {'Accept': 'application/json'},
        ).timeout(const Duration(seconds: 90));

        if (r.statusCode == 200) {
          final bodyStr = utf8.decode(r.bodyBytes);
          final decoded = jsonDecode(bodyStr);
          if (decoded is Map<String, dynamic>) {
            // Guard: Never cache a 'preparing' or error response in the app, and never let it replace good data
            if (decoded['status'] == 'preparing' || decoded['status'] == 'error' || decoded['error'] != null) {
              throw Exception('Server returned preparing status');
            }

            final parsed = await widget.parser(decoded);
            final realTime = decoded['generated_at'] ?? decoded['updated'] ?? TimeOfDay.fromDateTime(DateTime.now()).format(context);
            final updatedLabel = 'Last updated: $realTime';

            prefs.setString(cacheKey, bodyStr);
            prefs.setString(timeKey, updatedLabel);

            if (mounted) {
              setState(() {
                _data = parsed;
                _timeLabel = updatedLabel;
                _isSeedData = false;
                _updating = false;
                _hasInitialData = true;
                _isOfflineShowingSaved = false;
              });
            }
            return;
          }
        }
      } catch (_) {}

      if (!mounted) return;

      attempt++;
      if (attempt == 1) delaySeconds = 1;
      else if (attempt == 2) delaySeconds = 2;
      else if (attempt == 3) delaySeconds = 4;
      else delaySeconds = 10;

      if (attempt >= 2 && mounted && !_hasInitialData) {
        setState(() => _isOfflineShowingSaved = true);
      }

      await Future.delayed(Duration(seconds: delaySeconds));
    }

    if (mounted) {
      setState(() {
        _updating = false;
        _isOfflineShowingSaved = true;
      });
    }
  }

  Future<void> refresh() async {
    final prefs = await SharedPreferences.getInstance();
    await _backgroundRefresh(prefs, 'cache_${widget.path}', 'time_${widget.path}');
  }

  @override
  Widget build(BuildContext context) {
    if (!_hasInitialData || _data == null) {
      return const Center(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            CircularProgressIndicator(),
            SizedBox(height: 16),
            Text('Waking up the server, please wait...', style: TextStyle(color: Colors.orangeAccent)),
          ],
        ),
      );
    }

    return Column(
      children: [
        if (_updating)
          Container(
            padding: const EdgeInsets.symmetric(vertical: 4, horizontal: 12),
            color: Colors.deepPurple.withValues(alpha: 0.3),
            child: Row(
              mainAxisAlignment: MainAxisAlignment.center,
              children: const [
                SizedBox(width: 12, height: 12, child: CircularProgressIndicator(strokeWidth: 2)),
                SizedBox(width: 8),
                Text('Updating...', style: TextStyle(fontSize: 12, color: Colors.white70)),
              ],
            ),
          )
        else if (_isOfflineShowingSaved)
          Container(
            padding: const EdgeInsets.symmetric(vertical: 4, horizontal: 12),
            color: Colors.orange.withValues(alpha: 0.2),
            child: Row(
              mainAxisAlignment: MainAxisAlignment.center,
              children: [
                const Icon(Icons.offline_bolt_outlined, size: 14, color: Colors.orangeAccent),
                const SizedBox(width: 6),
                const Text('offline / showing saved data', style: TextStyle(fontSize: 12, color: Colors.orangeAccent)),
                const SizedBox(width: 12),
                InkWell(
                  onTap: refresh,
                  child: const Text('Retry', style: TextStyle(fontSize: 12, color: Colors.white, fontWeight: FontWeight.bold, decoration: TextDecoration.underline)),
                ),
              ],
            ),
          )
        else if (_isSeedData)
          Container(
            padding: const EdgeInsets.symmetric(vertical: 4, horizontal: 12),
            color: Colors.blue.withValues(alpha: 0.2),
            child: Row(
              mainAxisAlignment: MainAxisAlignment.center,
              children: [
                const Icon(Icons.history_outlined, size: 14, color: Colors.lightBlueAccent),
                const SizedBox(width: 6),
                Text(_timeLabel.isNotEmpty ? _timeLabel : 'Old Snapshot Data (Dec 2026)', style: const TextStyle(fontSize: 12, color: Colors.lightBlueAccent)),
              ],
            ),
          ),
        Expanded(
          child: widget.builder(context, _data as T, refresh),
        ),
      ],
    );
  }
}

class MarketTab extends StatelessWidget {
  const MarketTab({super.key});

  @override
  Widget build(BuildContext context) {
    return EndpointLoader<Map<String, dynamic>>(
      path: '/v1/market/ticker',
      parser: (json) async {
        Map<String, dynamic> dash = {};
        try {
          final prefs = await SharedPreferences.getInstance();
          String? dashJson = prefs.getString('cache_/v1/prediction/market');
          if (dashJson == null) {
            dashJson = await rootBundle.loadString('assets/seed/market.json');
          }
          final decoded = jsonDecode(dashJson);
          if (decoded is Map<String, dynamic>) {
            dash = decoded;
          }
        } catch (_) {}
        return {'ticker': json, 'dashboard': dash};
      },
      builder: (context, data, refresh) {
        final tickerRaw = data['ticker'];
        final dashRaw = data['dashboard'];
        final ticker = tickerRaw is Map<String, dynamic> ? tickerRaw : <String, dynamic>{};
        final dash = dashRaw is Map<String, dynamic> ? dashRaw : <String, dynamic>{};
        final btc = ticker['btc'] is Map ? ticker['btc'] as Map<String, dynamic> : <String, dynamic>{};
        final eth = ticker['eth'] is Map ? ticker['eth'] as Map<String, dynamic> : <String, dynamic>{};
        final price = (btc['price'] as num?)?.toDouble() ?? 0.0;
        final changeVal = (btc['change_24h'] as num?)?.toDouble() ?? 0.0;
        final ethPrice = (eth['price'] as num?)?.toDouble() ?? 0.0;
        final ethChangeVal = (eth['change_24h'] as num?)?.toDouble() ?? 0.0;

        final fngMap = dash['fear_and_greed'] is Map ? dash['fear_and_greed'] as Map<String, dynamic> : <String, dynamic>{};
        final fngVal = (fngMap['value'] as num?)?.toDouble() ?? 50.0;
        final fngLabel = fngMap['label']?.toString() ?? 'Neutral';
        final direction = dash['market_direction']?.toString() ?? 'Neutral';
        final directionColor = direction.toLowerCase().contains('bull')
            ? Colors.greenAccent
            : (direction.toLowerCase().contains('bear') ? Colors.redAccent : Colors.grey);

        Color fngColor = Colors.yellowAccent;
        if (fngVal <= 25) {
          fngColor = Colors.redAccent;
        } else if (fngVal <= 45) {
          fngColor = Colors.orangeAccent;
        } else if (fngVal >= 75) {
          fngColor = Colors.greenAccent;
        } else if (fngVal >= 55) {
          fngColor = Colors.lightGreenAccent;
        }

        return LayoutBuilder(
          builder: (context, constraints) {
            final isWide = constraints.maxWidth > 700;
            return RefreshIndicator(
              onRefresh: () async => refresh(),
              child: ListView(
                padding: const EdgeInsets.all(16),
                children: [
                  const Text('Market Intelligence', style: TextStyle(fontSize: 22, fontWeight: FontWeight.bold)),
                  const SizedBox(height: 16),
                  if (isWide)
                    Row(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Expanded(
                          child: _buildPriceCard(
                            title: 'Bitcoin (BTC-USDT)',
                            price: price,
                            changeVal: changeVal,
                            gradient: const LinearGradient(colors: [Color(0xFF7C5CFF), Color(0xFF4A28C4)]),
                          ),
                        ),
                        const SizedBox(width: 16),
                        Expanded(
                          child: _buildPriceCard(
                            title: 'Ethereum (ETH-USDT)',
                            price: ethPrice,
                            changeVal: ethChangeVal,
                            gradient: const LinearGradient(colors: [Color(0xFF3B82F6), Color(0xFF1D4ED8)]),
                          ),
                        ),
                      ],
                    )
                  else ...[
                    _buildPriceCard(
                      title: 'Bitcoin (BTC-USDT)',
                      price: price,
                      changeVal: changeVal,
                      gradient: const LinearGradient(colors: [Color(0xFF7C5CFF), Color(0xFF4A28C4)]),
                    ),
                    const SizedBox(height: 16),
                    _buildPriceCard(
                      title: 'Ethereum (ETH-USDT)',
                      price: ethPrice,
                      changeVal: ethChangeVal,
                      gradient: const LinearGradient(colors: [Color(0xFF3B82F6), Color(0xFF1D4ED8)]),
                    ),
                  ],
                  if (dash.isNotEmpty) ...[
                    const SizedBox(height: 16),
                    Card(
                      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
                      elevation: 4,
                      child: Padding(
                        padding: const EdgeInsets.all(20.0),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Row(
                              mainAxisAlignment: MainAxisAlignment.spaceBetween,
                              children: [
                                const Text('Market Direction', style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold)),
                                Chip(
                                  label: Text(direction, style: const TextStyle(fontWeight: FontWeight.bold)),
                                  backgroundColor: directionColor.withValues(alpha: 0.2),
                                  side: BorderSide(color: directionColor),
                                ),
                              ],
                            ),
                            const SizedBox(height: 12),
                            Text('Volatility Regime: ${dash['volatility_regime'] ?? 'N/A'}', style: const TextStyle(fontSize: 14)),
                            const SizedBox(height: 16),
                            const Text('Fear & Greed Gauge', style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold)),
                            const SizedBox(height: 8),
                            Row(
                              mainAxisAlignment: MainAxisAlignment.spaceBetween,
                              children: [
                                Text('${fngVal.toStringAsFixed(0)} / 100 ($fngLabel)', style: TextStyle(color: fngColor, fontWeight: FontWeight.bold)),
                              ],
                            ),
                            const SizedBox(height: 8),
                            ClipRRect(
                              borderRadius: BorderRadius.circular(8),
                              child: LinearProgressIndicator(
                                value: fngVal / 100.0,
                                minHeight: 12,
                                backgroundColor: Colors.white24,
                                valueColor: AlwaysStoppedAnimation<Color>(fngColor),
                              ),
                            ),
                            const SizedBox(height: 16),
                            Text(dash['short_term_outlook'] ?? '', style: const TextStyle(color: Colors.grey, height: 1.3)),
                          ],
                        ),
                      ),
                    ),
                  ],
                  const SizedBox(height: 16),
                  Text('Updated: ${ticker['updated'] ?? ''}',
                      style: Theme.of(context).textTheme.bodySmall?.copyWith(color: Colors.grey)),
                ],
              ),
            );
          },
        );
      },
    );
  }

  Widget _buildPriceCard({
    required String title,
    required double price,
    required double changeVal,
    required LinearGradient gradient,
  }) {
    final isPositive = changeVal >= 0;
    final formattedPct = formatPercent(changeVal);
    return Container(
      decoration: BoxDecoration(
        gradient: gradient,
        borderRadius: BorderRadius.circular(16),
        boxShadow: [
          BoxShadow(color: Colors.black.withValues(alpha: 0.2), blurRadius: 8, offset: const Offset(0, 4)),
        ],
      ),
      padding: const EdgeInsets.all(20),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(title, style: const TextStyle(fontSize: 14, color: Colors.white70, fontWeight: FontWeight.w500)),
          const SizedBox(height: 8),
          Text('\$${price.toStringAsFixed(2)}', style: const TextStyle(fontSize: 36, fontWeight: FontWeight.bold, color: Colors.white)),
          const SizedBox(height: 12),
          Row(
            children: [
              Container(
                padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
                decoration: BoxDecoration(
                  color: (isPositive ? Colors.greenAccent : Colors.redAccent).withValues(alpha: 0.2),
                  borderRadius: BorderRadius.circular(6),
                ),
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    Icon(
                      isPositive ? Icons.arrow_upward : Icons.arrow_downward,
                      size: 14,
                      color: isPositive ? Colors.greenAccent : Colors.redAccent,
                    ),
                    const SizedBox(width: 4),
                    Text(
                      '$formattedPct (24h)',
                      style: TextStyle(
                        fontSize: 14,
                        fontWeight: FontWeight.bold,
                        color: isPositive ? Colors.greenAccent : Colors.redAccent,
                      ),
                    ),
                  ],
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }
}

class ForecastTab extends StatefulWidget {
  const ForecastTab({super.key});

  @override
  State<ForecastTab> createState() => _ForecastTabState();
}

class _ForecastTabState extends State<ForecastTab> {
  String horizon = '24h';

  @override
  Widget build(BuildContext context) {
    return Column(
      children: [
        Padding(
          padding: const EdgeInsets.all(12.0),
          child: SegmentedButton<String>(
            segments: const [
              ButtonSegment(value: '1h', label: Text('1h')),
              ButtonSegment(value: '24h', label: Text('24h')),
              ButtonSegment(value: '7d', label: Text('7d')),
              ButtonSegment(value: '30d', label: Text('30d')),
            ],
            selected: {horizon},
            onSelectionChanged: (s) => setState(() => horizon = s.first),
          ),
        ),
        Expanded(
          child: EndpointLoader<Map<String, dynamic>>(
            key: ValueKey(horizon),
            path: '/v1/prediction/bitcoin?horizon=$horizon',
            parser: (json) async => json,
            builder: (context, d, refresh) {
              final predicted = (d['predicted'] as num?)?.toDouble() ?? 0.0;
              final low = (d['low'] as num?)?.toDouble() ?? 0.0;
              final high = (d['high'] as num?)?.toDouble() ?? 0.0;
              final beatsNaive = d['beats_naive'] == true;
              final mae = (d['mae'] as num?)?.toDouble() ?? 0.0;
              final naiveMae = (d['naive_mae'] as num?)?.toDouble() ?? 0.0;
              final factors = (d['factors'] as List?)?.cast<Map<String, dynamic>>() ?? [];

              return RefreshIndicator(
                onRefresh: () async => refresh(),
                child: ListView(
                  padding: const EdgeInsets.all(16),
                  children: [
                    Card(
                      child: Padding(
                        padding: const EdgeInsets.all(16.0),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Text('Bitcoin Prediction ($horizon)', style: const TextStyle(fontSize: 14, color: Colors.grey)),
                            const SizedBox(height: 6),
                            Text('\$${predicted.toStringAsFixed(2)}', style: const TextStyle(fontSize: 32, fontWeight: FontWeight.bold)),
                            const SizedBox(height: 8),
                            Text('80% error range: \$${low.toStringAsFixed(2)} to \$${high.toStringAsFixed(2)}',
                                style: const TextStyle(fontSize: 16, fontWeight: FontWeight.w500)),
                          ],
                        ),
                      ),
                    ),
                    const SizedBox(height: 12),
                    Card(
                      child: Padding(
                        padding: const EdgeInsets.all(16.0),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            const Text('Model Metrics', style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold)),
                            const SizedBox(height: 8),
                            Text('Model MAE: ${formatPercent(mae)}'),
                            Text('No-change Baseline MAE: ${formatPercent(naiveMae)}'),
                            Text('Beats Baseline: ${beatsNaive ? 'Yes' : 'No'}'),
                          ],
                        ),
                      ),
                    ),
                    if (factors.isNotEmpty) ...[
                      const SizedBox(height: 12),
                      const Text('Key Factors', style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold)),
                      const SizedBox(height: 8),
                      for (final f in factors)
                        (() {
                          final effect = (f['effect'] as num?)?.toDouble() ?? 0.0;
                          return Card(
                            child: ListTile(
                              leading: Icon(
                                effect >= 0 ? Icons.arrow_upward : Icons.arrow_downward,
                                color: effect >= 0 ? Colors.greenAccent : Colors.redAccent,
                              ),
                              title: Text(f['name'] ?? ''),
                              subtitle: Text(effect >= 0 ? 'Pushes forecast up' : 'Pushes forecast down'),
                            ),
                          );
                        }()),
                    ],
                    const SizedBox(height: 12),
                    Text('Disclaimer: ${d['disclaimer'] ?? ''}',
                        style: Theme.of(context).textTheme.bodySmall),
                  ],
                ),
              );
            },
          ),
        ),
      ],
    );
  }
}

class AiAnalysisTab extends StatelessWidget {
  const AiAnalysisTab({super.key});

  @override
  Widget build(BuildContext context) {
    return EndpointLoader<Map<String, dynamic>>(
      path: '/v1/ai/analysis',
      parser: (json) async => json,
      builder: (context, d, refresh) {
        final summary = d['summary']?.toString() ?? '';
        final evidence = (d['evidence'] as List?)?.cast<Map<String, dynamic>>() ?? [];

        return RefreshIndicator(
          onRefresh: () async => refresh(),
          child: ListView(
            padding: const EdgeInsets.all(16),
            children: [
              const Text('AI Market Analysis', style: TextStyle(fontSize: 20, fontWeight: FontWeight.bold)),
              const SizedBox(height: 12),
              Card(
                child: Padding(
                  padding: const EdgeInsets.all(16.0),
                  child: Text(summary, style: const TextStyle(fontSize: 16, height: 1.4)),
                ),
              ),
              if (evidence.isNotEmpty) ...[
                const SizedBox(height: 16),
                const Text('Quantitative Evidence', style: TextStyle(fontSize: 16, fontWeight: FontWeight.bold)),
                const SizedBox(height: 8),
                for (final ev in evidence)
                  Card(
                    child: ListTile(
                      title: Text(ev['field']?.toString() ?? ''),
                      subtitle: Text('Value: ${ev['value']}'),
                    ),
                  ),
              ],
              const SizedBox(height: 12),
              Text('Updated: ${d['updated'] ?? ''}\n${d['disclaimer'] ?? ''}', style: Theme.of(context).textTheme.bodySmall),
            ],
          ),
        );
      },
    );
  }
}

class AiChatTab extends StatefulWidget {
  const AiChatTab({super.key});

  @override
  State<AiChatTab> createState() => _AiChatTabState();
}

class _AiChatTabState extends State<AiChatTab> {
  final List<Map<String, String>> messages = [];
  final TextEditingController _controller = TextEditingController();
  bool loading = false;

  Future<void> _sendMessage() async {
    final text = _controller.text.trim();
    if (text.isEmpty || loading) return;
    _controller.clear();

    setState(() {
      messages.add({'role': 'user', 'text': text});
      loading = true;
    });

    try {
      final history = messages.length > 1
          ? messages.sublist(0, messages.length - 1).map((m) => {
                'role': m['role'] == 'user' ? 'user' : 'assistant',
                'content': m['text'] ?? '',
              }).toList()
          : <Map<String, String>>[];

      final r = await http.post(
        Uri.parse('$apiBaseUrl/v1/ai/chat'),
        headers: {'Content-Type': 'application/json', 'Accept': 'application/json'},
        body: jsonEncode({
          'message': text,
          'history': history,
        }),
      ).timeout(const Duration(seconds: 90));

      if (r.statusCode != 200) {
        throw Exception('Server returned ${r.statusCode}');
      }
      final decoded = jsonDecode(utf8.decode(r.bodyBytes));
      final respText = decoded['response']?.toString() ?? 'No response';
      final engine = decoded['engine']?.toString() ?? '';

      setState(() {
        messages.add({
          'role': 'assistant',
          'text': respText,
          'engine': engine,
        });
        loading = false;
      });
    } catch (e) {
      setState(() {
        messages.add({
          'role': 'assistant',
          'text': 'Error: $e',
        });
        loading = false;
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    return Column(
      children: [
        Expanded(
          child: messages.isEmpty
              ? const Center(
                  child: Padding(
                    padding: EdgeInsets.all(24.0),
                    child: Text(
                      'Ask CryptoIntel AI anything about BTC/ETH prices, price history, forecasts, or market sentiment.',
                      textAlign: TextAlign.center,
                      style: TextStyle(color: Colors.grey),
                    ),
                  ),
                )
              : ListView.builder(
                  padding: const EdgeInsets.all(16),
                  itemCount: messages.length,
                  itemBuilder: (context, index) {
                    final m = messages[index];
                    final isUser = m['role'] == 'user';
                    return Align(
                      alignment: isUser ? Alignment.centerRight : Alignment.centerLeft,
                      child: Container(
                        margin: const EdgeInsets.symmetric(vertical: 6),
                        padding: const EdgeInsets.all(12),
                        constraints: BoxConstraints(maxWidth: MediaQuery.of(context).size.width * 0.8),
                        decoration: BoxDecoration(
                          color: isUser ? const Color(0xFF7C5CFF).withValues(alpha: 0.3) : Colors.white12,
                          borderRadius: BorderRadius.circular(12),
                        ),
                        child: Text(m['text'] ?? '', style: const TextStyle(fontSize: 15, height: 1.3)),
                      ),
                    );
                  },
                ),
        ),
        if (loading) const LinearProgressIndicator(),
        Padding(
          padding: const EdgeInsets.all(8.0),
          child: Row(
            children: [
              Expanded(
                child: TextField(
                  controller: _controller,
                  decoration: const InputDecoration(
                    hintText: 'Ask about BTC/ETH price, history, or forecast...',
                    border: OutlineInputBorder(),
                    contentPadding: EdgeInsets.symmetric(horizontal: 12, vertical: 8),
                  ),
                  onSubmitted: (_) => _sendMessage(),
                ),
              ),
              const SizedBox(width: 8),
              IconButton.filled(
                onPressed: loading ? null : _sendMessage,
                icon: const Icon(Icons.send),
              ),
            ],
          ),
        ),
      ],
    );
  }
}

class RiskTab extends StatelessWidget {
  const RiskTab({super.key});

  @override
  Widget build(BuildContext context) {
    return EndpointLoader<Map<String, dynamic>>(
      path: '/v1/risk',
      parser: (json) async => json,
      builder: (context, d, refresh) {
        final alerts = (d['alerts'] as List?)?.cast<Map<String, dynamic>>() ?? [];
        return RefreshIndicator(
          onRefresh: () async => refresh(),
          child: ListView(
            padding: const EdgeInsets.all(16),
            children: [
              Text('Mempool Anomaly Screening (Sample size: ${d['sample_size'] ?? 0})',
                  style: const TextStyle(fontSize: 16, fontWeight: FontWeight.bold)),
              const SizedBox(height: 12),
              if (alerts.isEmpty)
                const Center(child: Text('No unusual mempool transactions detected.'))
              else
                for (final a in alerts)
                  Card(
                    child: ListTile(
                      leading: const Icon(Icons.warning_amber, color: Colors.orangeAccent),
                      title: Text('${a['reason']} (Score: ${(a['score'] as num?)?.toStringAsFixed(2)})'),
                      subtitle: Text('TXID: ${a['txid'] ?? ''}'),
                    ),
                  ),
              const SizedBox(height: 12),
              Text('Disclaimer: ${d['disclaimer'] ?? ''}', style: Theme.of(context).textTheme.bodySmall),
            ],
          ),
        );
      },
    );
  }
}
