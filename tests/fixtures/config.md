# Configuration

Acme Gateway reads its settings from `acme.yaml` and from environment variables.

## Options

| Option | Default | Description |
|---|---|---|
| timeout | 30 | Request timeout in seconds. |
| max_connections | 1024 | Maximum number of concurrent connections. |
| log_level | info | One of debug, info, warn or error. |
| tls_enabled | false | Enable TLS termination. |

## Environment variables

| Variable | Description |
|---|---|
| ACME_HOST | Address the gateway binds to. |
| ACME_PORT | Port the gateway listens on; defaults to 8080. |

## Examples

Example configuration:

```yaml
timeout: 45
log_level: debug
```

## Examples

A second section with the same heading, to make sure chunk ids do not collide.
