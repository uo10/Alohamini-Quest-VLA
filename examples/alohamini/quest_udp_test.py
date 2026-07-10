import socket
import json
import time

UDP_IP = "0.0.0.0"
UDP_PORT = 5005

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind((UDP_IP, UDP_PORT))

print(f"Listening on UDP {UDP_IP}:{UDP_PORT}")
print("Waiting for Unity / Quest data...")

last_time = time.time()
count = 0

while True:
    data, addr = sock.recvfrom(8192)
    count += 1

    try:
        msg = json.loads(data.decode("utf-8"))

        now = time.time()
        if now - last_time >= 1.0:
            print(f"\nReceive rate: {count} packets/s")
            count = 0
            last_time = now

        print("From:", addr)
        print("Raw JSON:", msg)
        print("-" * 60)

    except Exception as e:
        print("Bad packet:", e)
        print(data)
