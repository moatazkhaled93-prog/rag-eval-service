# API Rate Limits

This page explains how rate limiting works for the Northwind public REST API and how clients
should behave when they are throttled.

## Limits by plan

| Plan       | Requests per minute | Burst | Concurrent connections |
|------------|---------------------|-------|------------------------|
| Free       | 60                  | 10    | 2                      |
| Developer  | 600                 | 50    | 10                     |
| Business   | 3,000               | 200   | 50                     |
| Enterprise | Custom              | Custom| Custom                 |

Limits are applied per API key, not per IP address. Each key belongs to exactly one plan.

## Response headers

Every response includes three headers:

- `X-RateLimit-Limit`: the maximum number of requests allowed in the current window.
- `X-RateLimit-Remaining`: how many requests remain in the window.
- `X-RateLimit-Reset`: a Unix timestamp (seconds) at which the window resets.

## When you are throttled

When a client exceeds its limit the API returns HTTP status 429 Too Many Requests with a JSON body
`{"error": "rate_limited"}` and a `Retry-After` header giving the number of seconds to wait.
Clients should implement exponential backoff with jitter, starting at 1 second and capping at
60 seconds. Repeatedly ignoring 429 responses for more than 10 minutes may result in the key being
suspended for one hour.

## Endpoints with special limits

The `POST /v1/exports` endpoint is limited to 5 requests per hour on every plan because exports are
expensive to generate. Webhook delivery retries do not count against your quota.

## Requesting a higher limit

Business customers can request a temporary limit increase by opening a support ticket at least
three business days before an expected traffic spike.
