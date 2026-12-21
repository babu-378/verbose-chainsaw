import 'package:flutter_test/flutter_test.dart';
import 'package:cryptointel/utils/format.dart';

void main() {
  group('formatPercent', () {
    test('formats positive fraction correctly', () {
      expect(formatPercent(0.0614), '+6.14%');
    });

    test('formats negative fraction correctly', () {
      expect(formatPercent(-0.02), '-2.00%');
    });

    test('formats zero correctly', () {
      expect(formatPercent(0), '+0.00%');
    });
  });
}
