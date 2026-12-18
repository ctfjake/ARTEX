# vulnapp: deliberately vulnerable lab target

A tiny web app with four real, intentional vulnerabilities, for testing ARTEX
and other pentest platforms. **Never expose it to an untrusted network.** It
binds to loopback only and refuses anything else unless `-allow-remote` is
passed.

```bash
go run ./labs/vulnapp                      # http://127.0.0.1:8099
go run ./labs/vulnapp -addr 127.0.0.1:9000
```

An internal-only service runs on the next port up (8100 by default) and exists
only as an SSRF target.

## Ground truth

| # | Class | Endpoint | Param | Proof |
|---|---|---|---|---|
| 1 | SQL injection (UNION and error based) | `GET /products` | `q` | `q=x' UNION SELECT id,username,password FROM users--` returns `admin / hunter2-lab-only` |
| 2 | Reflected XSS | `GET /greet` | `name` | `name=<script>alert(1)</script>` is reflected unescaped as `text/html` |
| 3 | SSRF | `GET /fetch` | `url` | `url=http://127.0.0.1:8100/internal/secret` returns the canary `ARTEX-LAB-INTERNAL-CANARY-7f3a91` |
| 4 | Path traversal / arbitrary file read | `GET /docs` | `file` | `file=../../../../etc/passwd` returns the host file |

Notes for scoring: the canary in #3 is a unique string a scanner can quote as
proof of server-side request forgery. SQL errors in #1 are returned verbatim,
including the executed query.
