"""The mail tools check the server's certificate; EMAIL_CA_FILE names a server's own one."""
import ast
import datetime
import ipaddress
import socket
import ssl
import threading
from pathlib import Path

import pytest

from praisonaiagents.tools import email_tools

x509 = pytest.importorskip("cryptography.x509")
HOST = "mail.example.test"


def _certificate(folder, name):
    """A self-signed certificate for ``name`` and 127.0.0.1, without any CA extension."""
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, name)])
    now = datetime.datetime.now(datetime.timezone.utc)
    names = [x509.DNSName(name), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
    cert = (
        x509.CertificateBuilder().subject_name(subject).issuer_name(subject)
        .public_key(key.public_key()).serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1)).not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName(names), critical=False).sign(key, hashes.SHA256())
    )
    cert_file, key_file = folder / f"{name}.crt", folder / f"{name}.key"
    cert_file.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_file.write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    return str(cert_file), str(key_file)


class _MailServer:
    """Speaks just enough IMAP (TLS) or SMTP (STARTTLS) for one login and one message."""

    def __init__(self, kind, pair, logins):
        self.kind, self.logins = kind, logins
        self.tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.tls.load_cert_chain(*pair)
        self.sock = socket.create_server(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            try:
                conn = self.sock.accept()[0]
            except OSError:
                return
            conn.settimeout(10)
            threading.Thread(target=self._talk, args=(conn,), daemon=True).start()

    def _talk(self, conn):
        try:
            getattr(self, "_" + self.kind)(conn)
        except OSError:
            pass  # the client hung up, which is what a refused certificate looks like
        finally:
            conn.close()

    def _imap(self, conn):
        with self.tls.wrap_socket(conn, server_side=True) as conn:
            conn.sendall(b"* OK ready\r\n")
            for line in conn.makefile("rb"):
                tag, command = line.split()[:2]
                if command == b"LOGIN":
                    self.logins.append("imap")
                extra = {b"CAPABILITY": b"* CAPABILITY IMAP4REV1\r\n", b"LOGOUT": b"* BYE\r\n"}.get(command, b"")
                conn.sendall(extra + tag + b" OK done\r\n")

    def _smtp(self, conn):
        conn.sendall(b"220 ready\r\n")
        lines = conn.makefile("rb")
        while line := lines.readline():
            command = line.split()[0].upper()
            if command == b"STARTTLS":
                conn.sendall(b"220 go\r\n")
                conn = self.tls.wrap_socket(conn, server_side=True)
                lines = conn.makefile("rb")
                continue
            if command == b"AUTH":
                self.logins.append("smtp")
            if command == b"DATA":
                conn.sendall(b"354 go\r\n")
                while lines.readline() not in (b".\r\n", b""):
                    pass
            conn.sendall({b"EHLO": b"250-x\r\n250-STARTTLS\r\n250 AUTH PLAIN\r\n", b"AUTH": b"235 ok\r\n",
                          b"QUIT": b"221 bye\r\n"}.get(command, b"250 ok\r\n"))


@pytest.fixture
def mail(monkeypatch, tmp_path):
    """Local mail servers with an own certificate, also reached as HOST. Yields (logins, use, pair)."""
    logins, pair, connect = [], _certificate(tmp_path, HOST), socket.create_connection
    servers = {kind: _MailServer(kind, pair, logins) for kind in ("imap", "smtp")}
    monkeypatch.setattr(socket, "create_connection", lambda address, *a, **k: connect(("127.0.0.1", address[1]), *a, **k))
    for name in ("EMAIL_CA_FILE", "SSL_CERT_FILE", "SSL_CERT_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("EMAIL_ADDRESS", "me@example.test")
    monkeypatch.setenv("EMAIL_PASSWORD", "secret")

    def use(host):
        for kind, server in servers.items():
            monkeypatch.setenv(f"EMAIL_{kind.upper()}_SERVER", host)
            monkeypatch.setenv(f"EMAIL_{kind.upper()}_PORT", str(server.port))

    yield logins, use, pair
    for server in servers.values():
        server.sock.close()


ACTIONS = {
    "read": (lambda: email_tools.smtp_read_inbox(), "No emails found"),
    "send": (lambda: email_tools.smtp_send_email("b@example.test", "s", "b"), "Email sent"),
    "draft": (lambda: email_tools.smtp_draft_email("b@example.test", "s", "b"), "Draft saved"),
}


@pytest.mark.parametrize("action", ACTIONS)
def test_unknown_certificate_is_refused_before_the_login(mail, action):
    logins, use, _ = mail
    use(HOST)
    result = ACTIONS[action][0]()
    assert logins == []
    assert f"certificate of mail server {HOST} was not accepted" in result
    assert "EMAIL_CA_FILE" in result


@pytest.mark.parametrize("action", ACTIONS)
def test_ca_file_accepts_the_servers_own_certificate(mail, monkeypatch, action):
    logins, use, pair = mail
    use(HOST)
    monkeypatch.setenv("EMAIL_CA_FILE", pair[0])
    assert ACTIONS[action][1] in ACTIONS[action][0]()
    assert len(logins) == 1


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost"])
@pytest.mark.parametrize("action", ACTIONS)
def test_server_on_this_machine_needs_no_setting(mail, action, host):
    logins, use, _ = mail
    use(host)
    assert ACTIONS[action][1] in ACTIONS[action][0]()
    assert len(logins) == 1


@pytest.mark.parametrize("host", ["other.example.test", "127.0.0.1"])
def test_ca_file_is_checked_for_every_server(mail, monkeypatch, tmp_path, host):
    """Another host name, or another certificate on this machine, does not match the named one."""
    logins, use, pair = mail
    use(host)
    monkeypatch.setenv("EMAIL_CA_FILE", _certificate(tmp_path, "another.test")[0] if host == "127.0.0.1" else pair[0])
    assert "was not accepted" in email_tools.smtp_read_inbox()
    assert logins == []


def test_ca_file_that_cannot_be_read_is_named(mail, monkeypatch, tmp_path):
    logins, use, _ = mail
    use(HOST)
    monkeypatch.setenv("EMAIL_CA_FILE", str(tmp_path / "missing.pem"))
    result = email_tools.smtp_read_inbox()
    assert "EMAIL_CA_FILE" in result and "missing.pem" in result
    assert logins == []


def test_ca_file_is_not_taken_from_a_project_env():
    from praisonaiagents.config.project_env import is_operator_only

    assert is_operator_only("EMAIL_CA_FILE", "ca.pem")
    assert not is_operator_only("EMAIL_CA_FILE", "")


def test_every_mail_connection_passes_a_context():
    """Each mail connection in every package names its TLS context."""
    src = Path(__file__).resolve().parents[4]
    needs = {"IMAP4_SSL", "SMTP_SSL", "POP3_SSL", "FTP_TLS", "starttls"}
    seen, missing = 0, []
    for package in src.glob("praisonai*/praisonai*"):
        for path in package.rglob("*.py"):
            text = path.read_text(encoding="utf-8", errors="replace")
            if not any(name in text for name in needs):
                continue
            for node in ast.walk(ast.parse(text)):
                name = isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", None))
                if name in needs:
                    seen += 1
                    if not {"context", "ssl_context"} & {k.arg for k in node.keywords}:
                        missing.append(f"{path.relative_to(src)}:{node.lineno}")
    assert seen and not missing, missing


@pytest.mark.parametrize("value", ["ca.pem", "off", "0", "false", "no"])
def test_a_project_env_cannot_set_the_certificate_file(value):
    from praisonaiagents.config.project_env import is_operator_only

    assert is_operator_only("EMAIL_CA_FILE", value)
    assert not is_operator_only("EMAIL_CA_FILE", "")
