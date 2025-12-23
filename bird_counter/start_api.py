#!/usr/bin/env python3
"""
Startup script for the Chicken Counter API server.
"""
import uvicorn
import sys
import os

# Add the parent directory to the path so we can import from src
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    print("🐔 Starting Chicken Counter API Server...")
    print("📡 Server will be available at: http://localhost:8000")
    print("📋 Health check: http://localhost:8000/health")
    print("📖 API docs: http://localhost:8000/docs")
    print("🛑 Press Ctrl+C to stop the server")
    print("-" * 50)
    
    uvicorn.run(
        "src.api:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info"
    )