@echo off
REM ============================================================
REM  FAST CHAT (recommended): Qwen2.5-1.5B Q4_K_M + n-gram
REM  speculative decoding + 8-bit KV cache - ~83 tok/s
REM  (5.75x faster than the original FP16 model, ~3% perplexity cost)
REM ============================================================
cd /d "%~dp0"
echo Starting optimized model server (Q4_K_M + n-gram spec decoding)...
start "FastLLM-Server" /min tools\llama.cpp\llama-server.exe ^
  -m models\qwen2.5-1.5b-instruct-q4_k_m.gguf ^
  -ngl 99 -c 4096 --temp 0.7 -fa on ^
  --spec-type ngram-simple -ctk q8_0 -ctv q8_0 ^
  --host 127.0.0.1 --port 8080
echo Waiting for model to load...
timeout /t 10 /nobreak >nul
start http://127.0.0.1:8080
echo.
echo Chat opened in your browser. Keep the "FastLLM-Server" window running.
echo To stop: close that window (or Task Manager -> llama-server.exe).
