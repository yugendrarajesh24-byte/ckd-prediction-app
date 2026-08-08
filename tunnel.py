#!/usr/bin/env python3
"""
Ngrok tunnel for Streamlit app - allows external access
"""
from pyngrok import ngrok

# Set up tunnel to localhost:8510
public_url = ngrok.connect(8510, "http")
print("\n" + "="*60)
print("✅ TUNNEL CREATED - SHARE THIS LINK WITH YOUR FRIEND:")
print("="*60)
print(f"\n🌐 PUBLIC URL: {public_url}")
print("\n" + "="*60)
print("⏳ Tunnel is active while this script runs")
print("Press CTRL+C to stop the tunnel")
print("="*60 + "\n")

# Keep the tunnel running
try:
    ngrok_process = ngrok.get_ngrok_process()
    ngrok_process.proc.wait()
except KeyboardInterrupt:
    print("\n\n❌ Tunnel stopped.")
    ngrok.kill()
