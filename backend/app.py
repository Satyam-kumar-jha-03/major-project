"""
Application Gateway & Runner
Imports and runs app2 with production-ready settings.
"""
from app2 import app

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
