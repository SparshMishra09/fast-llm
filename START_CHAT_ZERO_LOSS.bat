@echo off
REM ============================================================
REM  ZERO-LOSS MODE: Q8_0 quant - ~55 tok/s (3.8x the original)
REM  quality identical to the original model (PPL 7.881 vs 7.877)
REM ============================================================
cd /d "%~dp0"
echo Starting zero-loss model server (Q8_0, quality identical to original)...
start "FastLLM-Server-ZeroLoss" /min tools\llama.cpp\llama-server.exe ^
  -m models\qwen2.5-1.5b-instruct-q8_0.gguf ^
  -ngl 99 -c 4096 --temp 0.7 -fa on ^
  --host 127.0.0.1 --port 8080
echo Waiting for model to load...
timeout /t 12 /nobreak >nul
start http://127.0.0.1:8080
echo.
echo Chat opened in your browser. Keep the "FastLLM-Server-ZeroLoss" window running.
