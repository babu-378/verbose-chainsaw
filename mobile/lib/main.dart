import 'dart:convert';
import 'package:flutter/material.dart';
import 'package:http/http.dart' as http;

const api = String.fromEnvironment('API', defaultValue: 'http://10.0.2.2:8000');
void main() => runApp(const MyApp());

class MyApp extends StatelessWidget {
  const MyApp({super.key});
  @override
  Widget build(BuildContext context) => MaterialApp(
        title: 'CryptoIntel',
        debugShowCheckedModeBanner: false,
        theme: ThemeData(
            colorScheme: ColorScheme.fromSeed(seedColor: const Color(0xFF7C5CFF), brightness: Brightness.dark),
            scaffoldBackgroundColor: const Color(0xFF0E1228)),
        home: const Home(),
      );
}

class Home extends StatefulWidget {
  const Home({super.key});
  @override
  State<Home> createState() => _HomeState();
}

class _HomeState extends State<Home> {
  int tab = 0, days = 1;
  @override
  Widget build(BuildContext context) {
    final pages = [
      Loader('/v1/market', market, key: const ValueKey('m')),
      Column(children: [
        SegmentedButton<int>(
            segments: const [ButtonSegment(value: 1, label: Text('24 hours')), ButtonSegment(value: 7, label: Text('7 days'))],
            selected: {days},
            onSelectionChanged: (s) => setState(() => days = s.first)),
        Expanded(child: Loader('/v1/forecast?days=$days', forecast, key: ValueKey(days))),
      ]),
      Loader('/v1/sentiment', sentiment, key: const ValueKey('s')),
      Loader('/v1/risk', risk, key: const ValueKey('r')),
    ];
    return Scaffold(
      appBar: AppBar(title: const Text('CryptoIntel')),
      body: SafeArea(child: pages[tab]),
      bottomNavigationBar: NavigationBar(
          selectedIndex: tab,
          onDestinationSelected: (i) => setState(() => tab = i),
          destinations: const [
            NavigationDestination(icon: Icon(Icons.home), label: 'Home'),
            NavigationDestination(icon: Icon(Icons.trending_up), label: 'Forecast'),
            NavigationDestination(icon: Icon(Icons.article), label: 'News'),
            NavigationDestination(icon: Icon(Icons.warning_amber), label: 'Risk'),
          ]),
    );
  }
}

class Loader extends StatefulWidget {
  final String path;
  final List<Widget> Function(Map<String, dynamic>) view;
  const Loader(this.path, this.view, {super.key});
  @override
  State<Loader> createState() => _LoaderState();
}

class _LoaderState extends State<Loader> {
  late Future<Map<String, dynamic>> data = load();
  Future<Map<String, dynamic>> load() async {
    final r = await http.get(Uri.parse('$api${widget.path}')).timeout(const Duration(seconds: 30));
    if (r.statusCode != 200) throw Exception('Server returned ${r.statusCode}');
    return jsonDecode(utf8.decode(r.bodyBytes));
  }

  Future<void> refresh() async {
    setState(() {
      data = load();
    });
  }

  @override
  Widget build(BuildContext context) => FutureBuilder(
      future: data,
      builder: (context, s) {
        if (s.connectionState != ConnectionState.done) return const Center(child: CircularProgressIndicator());
        if (s.hasError) {
          return Center(
              child: Column(mainAxisSize: MainAxisSize.min, children: [
            const Text('Could not load data. Check your connection and the server.'),
            const SizedBox(height: 12),
            FilledButton(onPressed: refresh, child: const Text('Try again')),
          ]));
        }
        final d = s.data!;
        return RefreshIndicator(
            onRefresh: refresh,
            child: ListView(padding: const EdgeInsets.all(16), children: [
              ...widget.view(d),
              const SizedBox(height: 16),
              Text('Source: ${d['source']}\nUpdated (UTC): ${d['updated']}\n${d['disclaimer']}',
                  style: Theme.of(context).textTheme.bodySmall),
            ]));
      });
}

Widget tile(String title, String sub, [IconData? icon]) =>
    Card(child: ListTile(leading: icon == null ? null : Icon(icon), title: Text(title), subtitle: Text(sub)));
String usd(num v) => '\$${v.toStringAsFixed(0)}';
String pct(num v) => '${(v * 100).toStringAsFixed(2)}%';

List<Widget> market(Map<String, dynamic> d) => [
      tile('${usd(d['price'])}  (${pct(d['change'])})', 'BTC-USD, last daily close'),
      SizedBox(height: 180, child: CustomPaint(painter: Line(List<num>.from(d['history'])))),
      const Text('Daily close, last 90 days'),
      tile('${d['volatility']['regime']} volatility', '${pct(d['volatility']['annualised'])} annualised'),
    ];

List<Widget> forecast(Map<String, dynamic> d) => [
      tile(usd(d['predicted']), '80% error range: ${usd(d['low'])} to ${usd(d['high'])}'),
      tile('Direction correct: ${pct(d['directional_accuracy'])}',
          'Model error ${pct(d['mae'])}, no-change baseline ${pct(d['naive_mae'])} (${d['test_days']} test days)'),
      for (final f in d['factors'])
        tile(f['name'], f['effect'] > 0 ? 'Pushes forecast up' : 'Pushes forecast down',
            f['effect'] > 0 ? Icons.arrow_upward : Icons.arrow_downward),
    ];

List<Widget> sentiment(Map<String, dynamic> d) => [
      tile('Headline sentiment',
          'Positive ${d['counts']['positive']}, neutral ${d['counts']['neutral']}, negative ${d['counts']['negative']}'),
      for (final n in d['items']) tile(n['title'], '${n['label']}, CoinDesk, ${n['published']}'),
    ];

List<Widget> risk(Map<String, dynamic> d) => [
      Text('Most unusual of ${d['sample_size']} recent mempool transactions'),
      for (final a in d['alerts'])
        tile('${a['reason']} (score ${(a['score'] as num).toStringAsFixed(2)})',
            '${a['txid'].substring(0, 24)}...', Icons.flag),
    ];

class Line extends CustomPainter {
  final List<num> v;
  Line(this.v);
  @override
  void paint(Canvas canvas, Size size) {
    final lo = v.reduce((a, b) => a < b ? a : b), hi = v.reduce((a, b) => a > b ? a : b);
    final path = Path();
    for (var i = 0; i < v.length; i++) {
      final x = size.width * i / (v.length - 1), y = size.height * (1 - (v[i] - lo) / (hi - lo + 1e-9));
      i == 0 ? path.moveTo(x, y) : path.lineTo(x, y);
    }
    canvas.drawPath(path, Paint()..color = const Color(0xFF9D85FF)..style = PaintingStyle.stroke..strokeWidth = 2);
  }

  @override
  bool shouldRepaint(Line old) => old.v != v;
}
