import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:cryptointel/api_config.dart';

void main() {
  group('resolveApiBaseUrl', () {
    test('uses the Android emulator host by default in debug', () {
      expect(
        resolveApiBaseUrl(
          isWeb: false,
          platform: TargetPlatform.android,
          override: '',
        ),
        'http://10.0.2.2:8001',
      );
    });

    test('uses an explicitly configured address for a physical device', () {
      expect(
        resolveApiBaseUrl(
          isWeb: false,
          platform: TargetPlatform.android,
          override: 'http://192.168.1.20:8001/',
        ),
        'http://192.168.1.20:8001',
      );
    });

    test('uses the host loopback address for web', () {
      expect(
        resolveApiBaseUrl(
          isWeb: true,
          platform: TargetPlatform.android,
          override: '',
        ),
        'http://127.0.0.1:8001',
      );
    });

    test('uses debug local loopback for unknown platform in debug without override', () {
      expect(
        resolveApiBaseUrl(
          isWeb: false,
          platform: TargetPlatform.iOS,
          override: '',
        ),
        'http://127.0.0.1:8001',
      );
    });
  });
}
