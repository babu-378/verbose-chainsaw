/// Formatting utilities for percentages and financial numbers.
library;

String formatPercent(num? value) {
  final v = value?.toDouble() ?? 0.0;
  final scaled = v * 100;
  final sign = scaled >= 0 ? '+' : '';
  return '$sign${scaled.toStringAsFixed(2)}%';
}
