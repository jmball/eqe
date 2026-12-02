"""HTTP/WebSocket server for experiment control (the server extra).

The server owns all instrument work and runs one operation at a time, each in
its own instrument session. Start it with eqe-server --config FILE. Importing
this package requires FastAPI; the core library does not.
"""
