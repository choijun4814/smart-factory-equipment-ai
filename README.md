# Smart Factory Equipment AI — BUILD 0005

- Version: 1.0.4
- Build: 0005
- Build date/time: 2026-11-30 15:00 KST

## 이번 수정
- 카메라 촬영과 갤러리 선택 버튼 분리
- 갤러리 선택은 `capture` 속성 없이 열어 Android 사진/파일 선택기를 표시
- 카메라 버튼은 후면 카메라 촬영을 요청
- PWA 설치용 192px/512px 아이콘, manifest, 서비스워커 캐시 갱신

## GitHub Pages 배포
1. ZIP 압축을 풉니다.
2. 폴더 안의 모든 파일과 숨김 `.github` 폴더를 저장소 최상위에 업로드해 기존 파일을 덮어씁니다.
3. GitHub Actions 배포 성공을 확인합니다.
4. 갤럭시 Chrome에서 사이트를 다시 열고 새로고침합니다.
5. Chrome 메뉴(⋮) → 앱 설치 또는 홈 화면에 추가를 선택합니다.

## 갤러리 사용
앱의 `갤러리에서 사진 선택` 버튼을 누릅니다. Android 선택기에서 사진 또는 갤러리 앱을 선택합니다. 앱/OS에 따라 메뉴 이름은 다를 수 있습니다.
