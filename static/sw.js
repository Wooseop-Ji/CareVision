// ChemiEye 보호자 앱 서비스워커 — PWA 설치 요건 충족 (웹푸시는 v2 확장 지점)
self.addEventListener("install", e => self.skipWaiting());
self.addEventListener("activate", e => self.clients.claim());
self.addEventListener("fetch", e => {});
