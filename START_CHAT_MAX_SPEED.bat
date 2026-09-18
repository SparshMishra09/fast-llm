@echo off
REM ============================================================
REM  MAXIMUM SPEED: Q4_0 quant - ~87 tok/s (6x the original)
REM  slightly higher quality cost (+6.4% perplexity vs original)
REM ============================================================
cd /d "%~dp0"
echo Starting max-speed model server (Q4_0 + n-gram spec decoding)...
start "FastLLM-Server-MaxSpeed" /min tools\llama.cpp\llama-server.exe ^
  -m models\qwen2.5-1.5b-instruct-q4_0.gguf ^
  -ngl 99 -c 4096 --temp 0.7 -fa on ^
  --spec-type ngram-simple -ctk q8_0 -ctv q8_0 ^
  --host 127.0.0.1 --port 8080
echo Waiting for model to load...
timeout /t 8 /nobreak >nul
start http://127.0.0.1:8080
echo.
echo Chat opened in your browser. Keep the "FastLLM-Server-MaxSpeed" window running.
