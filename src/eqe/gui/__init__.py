"""NiceGUI experiment-control client (the gui extra).

The client talks to eqe-server over HTTP and a WebSocket only. It never imports
eqe.experiment or eqe.instruments, so a machine running it needs neither the
instrument drivers nor the configuration file: every form is generated from the
server's GET /config description, and all validation happens on the server.
Start it with eqe-gui --backend http://HOST:PORT.
"""
