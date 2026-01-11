@echo off
echo ========================================
echo K-IFRS 1019 검증 GUI 실행
echo ========================================
echo.
echo 브라우저가 자동으로 열립니다...
echo URL: http://localhost:8502
echo.
echo 종료하려면 Ctrl+C를 누르세요.
echo ========================================
echo.

streamlit run app.py --server.port 8502

pause
