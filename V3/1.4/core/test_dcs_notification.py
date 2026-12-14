import socket
import threading
import unittest
from unittest.mock import patch

import dcs_notification


class DCSNotificationTransportTests(unittest.TestCase):
    def test_fixed_event_and_acknowledgement(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as server:
            server.bind(("127.0.0.1", 0))
            server.settimeout(2)
            received = []

            def reply():
                message, address = server.recvfrom(128)
                received.append(message)
                server.sendto(dcs_notification.ACK, address)

            worker = threading.Thread(target=reply)
            worker.start()
            with patch.object(dcs_notification, "PORT", server.getsockname()[1]):
                dcs_notification.notify_unmatched_command()
            worker.join(timeout=2)
            self.assertFalse(worker.is_alive())
            self.assertEqual(received, [dcs_notification.EVENT])

    def test_invalid_acknowledgement_is_an_error(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as server:
            server.bind(("127.0.0.1", 0))
            server.settimeout(2)

            def reply():
                _, address = server.recvfrom(128)
                server.sendto(b"unexpected", address)

            worker = threading.Thread(target=reply)
            worker.start()
            with patch.object(dcs_notification, "PORT", server.getsockname()[1]):
                with self.assertRaises(OSError):
                    dcs_notification.notify_unmatched_command()
            worker.join(timeout=2)
            self.assertFalse(worker.is_alive())


if __name__ == "__main__":
    unittest.main()
