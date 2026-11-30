# Smart Factory Equipment AI — BUILD 0004

- Version: 1.0.3
- Build: 0004
- Build date/time: 2026-11-30 14:51 KST

## 배포
1. ZIP 압축을 풉니다.
2. 압축을 푼 폴더 안의 `index.html`, `app.js`, `style.css`, `manifest.json`, `sw.js`, `version.json`, `assets` 폴더를 GitHub 저장소 최상위에 업로드합니다.
3. 기존 `.github/workflows/deploy.yml`은 유지하거나 이 패키지의 파일로 교체합니다.
4. GitHub 저장소 Settings → Pages → Source를 `GitHub Actions`로 설정합니다.
5. Actions 배포 완료 후 GitHub Pages 주소로 접속합니다.

## 분석 기능
- 이미지 분류: Transformers.js + `onnx-community/mobilenet_v2_0.35_96`
- 명판 OCR: Tesseract.js 한국어/영어
- 결과 및 기록: 브라우저 로컬 저장, CSV 내보내기
- PWA 설치: 갤럭시 Chrome 메뉴 → 앱 설치 또는 홈 화면에 추가

## 중요
- 사진 파일을 별도 서버로 업로드하지 않습니다. AI 모델과 OCR 라이브러리는 CDN에서 최초 다운로드하므로 인터넷이 필요합니다.
- MobileNet은 일반 사물 분류 모델이며 산업 설비 전용 모델이 아닙니다. 분석 후보는 참고용입니다.
- 브라우저 로컬 기록은 기기/브라우저에 저장되며 자동 동기화되지 않습니다.
- GitHub Pages는 정적 호스팅이며 DB/사용자 계정 기능을 제공하지 않습니다.
