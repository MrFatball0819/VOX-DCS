import socket


HOST = "127.0.0.1"
PORT = 47871
EVENT = b"VOX_DCS_UNMATCHED_V1"
ACK = b"VOX_DCS_SHOWN_V1"


def notify_unmatched_command():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as client:
        client.settimeout(1.0)
        client.connect((HOST, PORT))
        client.sendall(EVENT)
        if client.recv(64) != ACK:
            raise OSError("Unexpected response from the DCS notification hook")
