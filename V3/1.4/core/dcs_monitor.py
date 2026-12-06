import socket
import subprocess
import threading
import time
import json

class DCSLifecycleMonitor:
    def __init__(self, on_status_update, on_stream_log, on_telemetry_data):
        self.on_status_update = on_status_update
        self.on_stream_log = on_stream_log
        self.on_telemetry_data = on_telemetry_data
        self.running = True
        self.dcs_running_cache = False  # Asynchronous process cache
        self.telemetry_last_received = 0.0

    def _telemetry_is_active(self):
        return time.monotonic() - self.telemetry_last_received <= 5

    def start(self):
        # Start background DCS process monitor
        threading.Thread(target=self._process_checker_worker, daemon=True).start()
        # Start TCP lifecycle thread
        threading.Thread(target=self._tcp_monitor_worker, daemon=True).start()
        # Start UDP telemetry listener thread
        threading.Thread(target=self._udp_telemetry_worker, daemon=True).start()

    def _process_checker_worker(self):
        """Asynchronously checks if dcs.exe is running to avoid blocking TCP/UDP threads."""
        while self.running:
            try:
                startupinfo = subprocess.STARTUPINFO()
                if hasattr(subprocess, 'STARTF_USESHOWWINDOW'):
                    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW

                output = subprocess.check_output(
                    ["tasklist", "/nh", "/fi", "imagename eq dcs.exe"], 
                    startupinfo=startupinfo,
                    universal_newlines=True,
                    timeout=2
                )
                self.dcs_running_cache = "dcs.exe" in output.lower()
            except Exception:
                self.dcs_running_cache = False
            
            time.sleep(3)

    def _tcp_monitor_worker(self):
        TCP_IP = "127.0.0.1"
        TCP_PORT = 7889
        
        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        
        try:
            server_sock.bind((TCP_IP, TCP_PORT))
            server_sock.listen(1)
            server_sock.settimeout(1.0)
            self.on_stream_log(f"[System] TCP Server bound to {TCP_IP}:{TCP_PORT}")
        except Exception as e:
            self.on_stream_log(f"[System] Failed to bind TCP port {TCP_PORT}: {e}")
            return

        while self.running:
            if not self.dcs_running_cache:
                self.on_status_update("Not Running", "gray", "Waiting for DCS...", "gray", "Standby", "gray", "Idle (Waiting for Simulator)", "gray")
                time.sleep(2)
                continue

            telemetry_active = self._telemetry_is_active()
            mission_text = "Mission Loaded (Telemetry)" if telemetry_active else "In Menu / Main Screen"
            mission_color = "cyan" if telemetry_active else "orange"
            server_text = "Active (UDP Telemetry)" if telemetry_active else "Standby"
            server_color = "green" if telemetry_active else "gray"
            mode_text = "Deterministic State Engine (Live)" if telemetry_active else "Pending Detection..."
            mode_color = "cyan" if telemetry_active else "gray"
            self.on_status_update("Running (DCS.exe)", "green", mission_text, mission_color, server_text, server_color, mode_text, mode_color)

            try:
                # Non-blocking accept check
                conn, addr = server_sock.accept()
                conn.settimeout(1.0)
                self.on_stream_log(f"[Network] DCS TCP Stream Connected from {addr}")

                last_heartbeat = time.monotonic()
                probe_active = False
                receive_buffer = b""
                while self.running and self.dcs_running_cache:
                    try:
                        data = conn.recv(1024)
                        if not data:
                            self.on_stream_log("[Network] TCP connection sent empty payload (closing).")
                            break

                        receive_buffer += data
                        while b"\n" in receive_buffer:
                            line, receive_buffer = receive_buffer.split(b"\n", 1)
                            if line.strip() == b"PING":
                                last_heartbeat = time.monotonic()
                                if not probe_active:
                                    probe_active = True
                                    self.on_status_update("Running (DCS.exe)", "green", "Mission Loaded (TCP Connected)", "cyan", "Active (TCP Reverse-Link)", "green", "Deterministic State Engine (Live)", "cyan")
                                    self.on_stream_log("[Network] Lua export TCP probe active.")
                            elif line.strip():
                                stream_text = line.decode("utf-8", errors="ignore").strip()
                                self.on_stream_log(f"[DCS Stream] {stream_text}")

                        if receive_buffer and not b"PING\n".startswith(receive_buffer):
                            stream_text = receive_buffer.decode("utf-8", errors="ignore").strip()
                            if stream_text:
                                self.on_stream_log(f"[DCS Stream] {stream_text}")
                            receive_buffer = b""

                        if len(receive_buffer) > 4096:
                            self.on_stream_log("[Network] TCP message exceeded the allowed buffer size.")
                            break
                        if probe_active and time.monotonic() - last_heartbeat > 6:
                            self.on_stream_log("[Network] TCP probe heartbeat timed out.")
                            break
                    except socket.timeout:
                        if time.monotonic() - last_heartbeat > 6:
                            self.on_stream_log("[Network] TCP probe heartbeat timed out.")
                            break
                        continue
                    except Exception as recv_err:
                        self.on_stream_log(f"[Network] TCP Recv Error: {recv_err}")
                        break

                conn.close()
                telemetry_active = self._telemetry_is_active()
                mission_text = "Mission Loaded (Telemetry)" if telemetry_active else "In Menu / Main Screen"
                mission_color = "cyan" if telemetry_active else "orange"
                server_text = "Active (UDP Telemetry)" if telemetry_active else "Standby"
                server_color = "green" if telemetry_active else "gray"
                mode_text = "Deterministic State Engine (Live)" if telemetry_active else "Pending Detection..."
                mode_color = "cyan" if telemetry_active else "gray"
                self.on_status_update("Running (DCS.exe)", "green", mission_text, mission_color, server_text, server_color, mode_text, mode_color)
                self.on_stream_log("[System] DCS TCP connection closed. Mission ended.")

            except socket.timeout:
                pass
            except Exception as e:
                self.on_stream_log(f"[Network] TCP Server Error: {e}")

            time.sleep(0.5)

    def _udp_telemetry_worker(self):
        UDP_IP = "127.0.0.1"
        UDP_PORT = 7788

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        
        try:
            sock.bind((UDP_IP, UDP_PORT))
            sock.settimeout(1.0)
            self.on_stream_log(f"[System] UDP Telemetry bound to {UDP_IP}:{UDP_PORT}")
        except Exception as e:
            self.on_stream_log(f"[System] Failed to bind UDP telemetry port {UDP_PORT}: {e}")
            return

        while self.running:
            try:
                data, addr = sock.recvfrom(2048)
                if data:
                    payload = json.loads(data.decode("utf-8"))
                    self.telemetry_last_received = time.monotonic()
                    self.on_telemetry_data(payload)
                    self.on_status_update("Running (DCS.exe)", "green", "Mission Loaded (Telemetry)", "cyan", "Active (UDP Telemetry)", "green", "Deterministic State Engine (Live)", "cyan")
            except socket.timeout:
                continue
            except Exception as e:
                self.on_stream_log(f"[Network] UDP telemetry error: {e}")

    def stop(self):
        self.running = False