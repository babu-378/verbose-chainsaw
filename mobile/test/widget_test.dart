import 'package:flutter_test/flutter_test.dart';
import 'package:cryptointel/main.dart';

void main() {
  testWidgets('CryptoIntel app loads', (tester) async {
    await tester.pumpWidget(const MyApp());

    expect(find.text('CryptoIntel'), findsOneWidget);
    expect(find.text('Market'), findsOneWidget);
    expect(find.text('Forecast'), findsOneWidget);
    expect(find.text('AI Analysis'), findsOneWidget);
    expect(find.text('AI Chat'), findsOneWidget);
    expect(find.text('Risk'), findsOneWidget);
  });
}
