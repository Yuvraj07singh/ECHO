"""
echo.api — Web API and WebSocket server
=========================================

FastAPI application, REST routes, and WebSocket handlers for real-time
sign-language recognition.
"""

from echo.api.app import create_app
from echo.api.routes import register_routes
from echo.api.websocket_handler import register_websockets

__all__ = [
    "create_app",
    "register_routes",
    "register_websockets",
]
