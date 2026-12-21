import 'package:flutter/foundation.dart';

const String _apiOverride = String.fromEnvironment('API');

final ValueNotifier<String?> userApiBaseUrl = ValueNotifier<String?>(null);

String get apiBaseUrl {
  final configured = _apiOverride.trim();
  if (!kDebugMode) {
    if (configured.isNotEmpty) {
      return configured.replaceFirst(RegExp(r'/+$'), '');
    }
    return 'https://api.not-configured.invalid';
  }

  if (userApiBaseUrl.value != null && userApiBaseUrl.value!.trim().isNotEmpty) {
    return userApiBaseUrl.value!.trim().replaceFirst(RegExp(r'/+$'), '');
  }
  return resolveApiBaseUrl(
    isWeb: kIsWeb,
    platform: defaultTargetPlatform,
    override: configured,
  );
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
  if (isWeb) {
    return 'http://127.0.0.1:8001';
  }
  if (platform == TargetPlatform.android) {
    return 'http://10.0.2.2:8001';
  }
  return 'http://127.0.0.1:8001';
}
