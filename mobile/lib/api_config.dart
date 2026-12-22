import 'package:flutter/foundation.dart';

const String _apiOverride = String.fromEnvironment('API');

final ValueNotifier<String?> userApiBaseUrl = ValueNotifier<String?>(null);

String get apiBaseUrl {
  final configured = _apiOverride.trim();
  if (configured.isNotEmpty) {
    return configured.replaceFirst(RegExp(r'/+$'), '');
  }
  if (userApiBaseUrl.value != null && userApiBaseUrl.value!.trim().isNotEmpty) {
    return userApiBaseUrl.value!.trim().replaceFirst(RegExp(r'/+$'), '');
  }
  if (kDebugMode) {
    if (kIsWeb) {
      return 'http://127.0.0.1:8001';
    }
    return 'http://10.0.2.2:8001';
  }
  return 'https://bitsense-ai.onrender.com';
}

String resolveApiBaseUrl({
  required bool isWeb,
  required TargetPlatform platform,
  required String override,
}) {
  final configured = override.trim();
  if (configured.isNotEmpty) {
    return configured.replaceFirst(RegExp(r'/+$'), '');
  }
  if (kDebugMode) {
    if (isWeb) {
      return 'http://127.0.0.1:8001';
    }
    if (platform == TargetPlatform.android) {
      return 'http://10.0.2.2:8001';
    }
    return 'http://127.0.0.1:8001';
  }
  return 'https://bitsense-ai.onrender.com';
}
