# HeavyDB v10.0.1 Release Notes

## HeavyDB \- New Features & Improvements

* Enforce per-query CPU result memory limits (`executor-per-query-max-cpu-result-mem-ratio`) when using pool-backed output buffers (the default). Queries that previously exceeded the limit now run with fewer, smaller output buffers or fail with a clear error.  
* Reject set-based `COUNT(DISTINCT)` queries that would exceed available memory before execution, with an error recommending `APPROX_COUNT_DISTINCT` or fewer groups.  
* Standardize Java dependency versions across Java modules and update the Java HTTPS transport to use a current TLS API, with unchanged hostname verification behavior.  
* Update third-party dependencies to address security findings.  
* Update some dependency download sources for improved reliability.  

## HeavyDB \- Fixed Issues

* Fixed a server crash when a single query's result memory and input data together exceeded the CPU buffer pool, by accounting for combined input and result memory before execution and improving retry and allocation failure handling. Failed queries are also no longer reported as executing in the executor statistics system table.  
* Fixed memory accounting for set-based `COUNT(DISTINCT)` operations with high-cardinality `GROUP BY`, enabled prompt interruption using `KILL QUERY`, and fixed `SHOW QUERIES` reporting a stale status during multi-step queries.  
* Fixed table and dictionary corruption, and a subsequent server crash, caused by a `CREATE TABLE` that failed to commit (for example, because the catalog was busy) leaving stale catalog state or directories on disk.  
* Fixed a thread safety issue in random string generation across concurrent sessions.  
* Fixed Rocky Linux 8 dependency builds failing when the UBI AppStream repository is ahead of the Rocky base repositories.

## HeavyRender \- Fixed Issues

* Fixed Wind Barb rendering errors and crashes when using the `quantizeDirection` Vega property with data-driven or constant direction inputs. Any non-zero value of `quantizeDirection` now enables quantization.

## Immerse \- New Features & Improvements

* Update third-party dependencies, including the HEAVY.AI connector and charting libraries, to address security findings.

## Webserver \- Behavior Changes

* Webserver no longer trusts client IP forwarding headers (such as `X-Forwarded-For`) by default; unless trusted proxies are configured, the client IP is the address of the directly connected peer. Deployments behind a load balancer or reverse proxy should set the new `--trusted-proxy-cidrs` flag (config option `web.trusted-proxy-cidrs`) to the proxy's network ranges in CIDR notation to continue seeing real client IPs. When set, only `X-Forwarded-For` is used (`X-Real-IP` is ignored), and private, loopback, and link-local networks are not trusted unless listed.
 
## Webserver \- New Features & Improvements

* Update third-party dependencies, including the Go toolchain, to address security findings.

## HeavyIQ \- New Features & Improvements

* Update third-party dependencies, including updates to address security findings.
