# Allowlist egress proxy for agent containers (src/eip_bench/runtime/agent_sandbox.py). The harness runs one proxy
# per agent harness, on the egress network and on the per-attempt internal networks of that harness only, with the
# harness's list (allowlist.<harness>) mounted over /etc/tinyproxy/allowlist: it forwards CONNECT/HTTP only to
# those hosts. The image's own list is empty: a proxy started without a list mounted forwards nothing.
FROM alpine:3.20
RUN apk add --no-cache tinyproxy && : > /etc/tinyproxy/allowlist
COPY tinyproxy.conf /etc/tinyproxy/tinyproxy.conf
USER tinyproxy
EXPOSE 8888
CMD ["tinyproxy", "-d", "-c", "/etc/tinyproxy/tinyproxy.conf"]
