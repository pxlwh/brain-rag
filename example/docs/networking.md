---
title: Reverse proxy
tags: [infrastructure, networking]
status: done
---

# Reverse proxy

nginx terminates TLS and reverse-proxies internal services.

- Public services listen on 443; the app server runs on port 8080 behind it.
- Security headers (CSP, HSTS) are set at the proxy layer.
