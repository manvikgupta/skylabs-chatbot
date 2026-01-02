import http.server
import socketserver
import webbrowser
import threading
import time
import os

# Set the port for the server
PORT = 8081

# Create a simple HTTP request handler
Handler = http.server.SimpleHTTPRequestHandler

# Change to the current directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Create the server
with socketserver.TCPServer(("", PORT), Handler) as httpd:
    print(f"Serving chatbot widget at http://localhost:{PORT}/simple_chatbot_widget.html")
    
    # Open the browser automatically
    webbrowser.open(f"http://localhost:{PORT}/simple_chatbot_widget.html")
    
    print("Press Ctrl+C to stop the server")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")